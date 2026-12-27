#!/usr/bin/env python3
"""
argparse GUI-Runner
====================
Lädt ein beliebiges Python-Skript, das `argparse` verwendet, extrahiert
dessen ArgumentParser (ohne das Skript "richtig" laufen zu lassen) und
baut daraus automatisch ein Eingabeformular. Beim Klick auf "Ausführen"
wird das Original-Skript als Subprozess mit den eingegebenen Parametern
gestartet; die Ausgabe erscheint im Terminalfenster, aus dem grun.py
ausgeführt wurde.

Funktioniert mit Skripten, die irgendwo (egal ob auf Modulebene oder
in einer per `if __name__ == "__main__":` geschützten Funktion)
`argparse.ArgumentParser(...)` + `.parse_args()` / `.parse_known_args()`
aufrufen.

Start:
    python grun.py [Skript]      (Voreinstellung: ClusterSummary.py)

Die grafische Oberfläche verwendet Tcl/Tk (Modul tkinter), das in den meisten
Python-Installationen enthalten ist; unter Debian, Ubuntu und Raspberry Pi OS
ggf. mit `sudo apt install python3-tk` nachinstallieren.


            Code generated with Claude AI, June 2026
            Tcl/Tk version (replaces PyQt5), December 2026
"""

import sys
import os
import runpy
import argparse
import shlex
from typing import Optional, List
import subprocess

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# --------------------------------------------------------------------------
# 1) Parser-Extraktion: Skript so weit ausführen, bis parse_args() aufgerufen
#    wird, dann abbrechen und den Parser einsammeln.
# --------------------------------------------------------------------------


class _ParserCaptured(Exception):
    """Wird geworfen, sobald parse_args()/parse_known_args() abgefangen wurde."""

    def __init__(self, parser: argparse.ArgumentParser):
        self.parser = parser


def extract_parser(script_path: str) -> argparse.ArgumentParser:
    """
    Führt das Skript in einem isolierten Prozess-Namespace aus und fängt
    den ersten Aufruf von ArgumentParser.parse_args()/parse_known_args() ab,
    um den fertig konfigurierten Parser zu erhalten - OHNE dass das
    eigentliche Programm (z.B. Dateiverarbeitung) tatsächlich losläuft.
    """
    orig_parse_args = argparse.ArgumentParser.parse_args
    orig_parse_known_args = argparse.ArgumentParser.parse_known_args

    def fake_parse_args(self, *a, **kw):
        raise _ParserCaptured(self)

    def fake_parse_known_args(self, *a, **kw):
        raise _ParserCaptured(self)

    argparse.ArgumentParser.parse_args = fake_parse_args
    argparse.ArgumentParser.parse_known_args = fake_parse_known_args

    old_argv = sys.argv
    try:
        sys.argv = [script_path]
        try:
            runpy.run_path(script_path, run_name="__main__")
        except _ParserCaptured as captured:
            return captured.parser
        except SystemExit:
            raise RuntimeError(
                "Das Skript hat sich beendet, bevor argparse.parse_args() "
                "aufgerufen wurde (z.B. wegen eines Fehlers oder fehlender "
                "Bedingung). Parser konnte nicht extrahiert werden."
            )
        raise RuntimeError(
            "Im Skript wurde kein ArgumentParser.parse_args()-Aufruf "
            "gefunden (evtl. wird er nicht unter "
            "`if __name__ == \"__main__\":` aufgerufen)."
        )
    finally:
        sys.argv = old_argv
        argparse.ArgumentParser.parse_args = orig_parse_args
        argparse.ArgumentParser.parse_known_args = orig_parse_known_args


# --------------------------------------------------------------------------
# 2) Dynamisches Formular aus den Actions des Parsers bauen
# --------------------------------------------------------------------------


class Field:
    """Hält Tk-Variable + Action zusammen und weiß, wie man daraus CLI-Tokens baut."""

    def __init__(self, action: argparse.Action, var: tk.Variable):
        self.action = action
        self.var = var
        self.is_flag = isinstance(var, tk.BooleanVar)
        self.is_multi = action.nargs in ("*", "+") or isinstance(action.nargs, int) and action.nargs > 1

    def name(self) -> str:
        return "/".join(self.action.option_strings) or self.action.dest

    def primary_flag(self) -> str:
        # bevorzugt die lange Form
        long_opts = [o for o in self.action.option_strings if o.startswith("--")]
        return long_opts[0] if long_opts else self.action.option_strings[0]

    def to_argv(self) -> List[str]:
        if self.is_flag:
            return [self.primary_flag()] if self.var.get() else []

        text = self.var.get().strip()
        if text == "":
            return []
        tokens = shlex.split(text) if self.is_multi else [text]
        return [self.primary_flag(), *tokens] if self.action.option_strings else tokens

    def is_required_but_empty(self) -> bool:
        return self.action.required and not self.is_flag and self.var.get().strip() == ""


class ArgForm(ttk.Frame):
    """Formular mit passenden Eingabefeldern für einen ArgumentParser"""

    def __init__(self, parent, parser: argparse.ArgumentParser, on_change):
        super().__init__(parent, padding=8)
        self.columnconfigure(1, weight=1)
        self.fields: List[Field] = []

        row = 0
        for action in parser._actions:
            if isinstance(action, argparse._HelpAction):
                continue
            field = self._add_field(action, row)
            field.var.trace_add("write", on_change)
            self.fields.append(field)
            label = field.name() + (" *" if action.required else "") + ":"
            ttk.Label(self, text=label).grid(row=row, column=0, sticky="e", padx=(0, 8), pady=(6, 0))
            row += 1
            hints = [action.help] if action.help else []
            if field.is_multi:
                hints.append("(mehrere Werte, leerzeichengetrennt)")
            if hints:
                help_lbl = ttk.Label(self, text=" ".join(hints), foreground="#666", font=("TkDefaultFont", 9, "italic"))
                help_lbl.grid(row=row, column=1, sticky="ew")
                # Umbruch an Breite der Eingabefelder anpassen
                help_lbl.bind("<Configure>", lambda e: e.widget.configure(wraplength=e.width))
                row += 1

    def _add_field(self, action: argparse.Action, row: int) -> Field:
        grid_opts = dict(row=row, column=1, pady=(6, 0))
        default = "" if action.default in (None, argparse.SUPPRESS) else action.default

        # store_true / store_false -> Checkbox, Häkchen bedeutet "Option angeben"
        if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
            var = tk.BooleanVar(self, value=False)
            ttk.Checkbutton(self, variable=var).grid(sticky="w", **grid_opts)
            return Field(action, var)

        # choices -> Combobox
        if action.choices:
            var = tk.StringVar(self, value=str(default))
            items = [str(c) for c in action.choices]
            if not action.required:
                items.insert(0, "")  # leer: Option nicht angeben
            box = ttk.Combobox(self, textvariable=var, values=items, state="readonly")
            box.unbind_class("TCombobox", "<MouseWheel>")  # Mausrad soll nur blättern, nicht Werte ändern
            box.unbind_class("TCombobox", "<Button-4>")
            box.unbind_class("TCombobox", "<Button-5>")
            box.grid(sticky="ew", **grid_opts)
            return Field(action, var)

        # alles andere (str/int/float/Liste/positional) -> Textfeld
        if isinstance(default, (list, tuple)):
            default = shlex.join(str(x) for x in default)
        var = tk.StringVar(self, value=str(default))
        if self._looks_like_path(action):
            box = ttk.Frame(self)
            box.columnconfigure(0, weight=1)
            box.grid(sticky="ew", **grid_opts)
            ttk.Entry(box, textvariable=var).grid(row=0, column=0, sticky="ew")
            ttk.Button(box, text="...", width=3, command=lambda: self._pick_file(var)).grid(
                row=0, column=1, padx=(4, 0)
            )
        else:
            ttk.Entry(self, textvariable=var).grid(sticky="ew", **grid_opts)
        return Field(action, var)

    @staticmethod
    def _looks_like_path(action: argparse.Action) -> bool:
        """Erkennt anhand von Options-Namen, dest und Metavar, ob es sich um
        einen Datei- oder Pfad-Parameter handelt ('file' oder 'path')."""
        candidates = [*action.option_strings, action.dest or "", str(action.metavar or "")]
        haystack = " ".join(candidates).lower()
        return "file" in haystack or "path" in haystack

    def _pick_file(self, var: tk.StringVar):
        """Datei-Dialog öffnen und den gewählten Pfad ins Textfeld schreiben"""
        path = filedialog.askopenfilename(
            parent=self, title="Datei wählen", initialdir=os.path.dirname(var.get().strip()) or os.getcwd()
        )
        if path:
            var.set(path)

    def build_argv(self) -> List[str]:
        missing = [f.name() for f in self.fields if f.is_required_but_empty()]
        if missing:
            raise ValueError(f"Pflichtfelder fehlen: {', '.join(missing)}")

        # zuerst Positionsargumente, dann Optionen
        argv: List[str] = []
        for f in sorted(self.fields, key=lambda f: bool(f.action.option_strings)):
            argv.extend(f.to_argv())
        return argv


# --------------------------------------------------------------------------
# 3) Hauptfenster
# --------------------------------------------------------------------------


class MainWindow(tk.Tk):
    def __init__(self, script: str):
        super().__init__()
        self.title("argparse GUI-Runner")
        self.geometry("600x750")
        self.minsize(400, 300)

        self.script_path: Optional[str] = None
        self.form: Optional[ArgForm] = None
        self.process: Optional[subprocess.Popen] = None

        self.path_var = tk.StringVar(self, value=script)
        self.preview_var = tk.StringVar(self)
        self.status_var = tk.StringVar(self, value="Bereit.")
        self._build_ui()

        if os.path.isfile(script):
            self._load_script()

    # ---------------------------------------------------------------- UI --
    def _build_ui(self):
        # Datei wählen
        top = ttk.LabelFrame(self, text="Zielskript", padding=6)
        top.pack(side="top", fill="x", padx=8, pady=(8, 4))
        entry = ttk.Entry(top, textvariable=self.path_var)
        entry.pack(side="left", fill="x", expand=True)
        entry.bind("<Return>", self._load_script)
        ttk.Button(top, text="Durchsuchen...", command=self._browse_script).pack(side="left", padx=4)
        ttk.Button(top, text="Laden", command=self._load_script).pack(side="left")

        # Statuszeile und Run-Leiste (vor dem Formular, damit sie immer sichtbar bleiben)
        ttk.Label(self, textvariable=self.status_var, padding=(8, 2)).pack(side="bottom", fill="x")
        run = ttk.Frame(self)
        run.pack(side="bottom", fill="x", padx=8, pady=4)
        ttk.Label(run, text="Befehl:").pack(side="left")
        self.quit_btn = ttk.Button(run, text="Beenden", command=self.destroy)
        self.quit_btn.pack(side="right")
        self.run_btn = ttk.Button(run, text="▶ Ausführen", command=self._run_script, state="disabled")
        self.run_btn.pack(side="right", padx=4)
        self.cmd_preview = ttk.Entry(run, textvariable=self.preview_var, state="readonly")
        self.cmd_preview.pack(side="left", fill="x", expand=True, padx=4)

        # Formularbereich (scrollbar)
        middle = ttk.Frame(self)
        middle.pack(side="top", fill="both", expand=True, padx=8, pady=4)
        self.canvas = tk.Canvas(middle, highlightthickness=0, background=ttk.Style(self).lookup("TFrame", "background"))
        vscroll = ttk.Scrollbar(middle, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=vscroll.set)
        vscroll.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.form_id = self.canvas.create_window((0, 0), anchor="nw")
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self.form_id, width=e.width))
        self.bind_all("<MouseWheel>", lambda e: self._scroll(-1 if e.delta > 0 else 1))  # Windows, macOS
        self.bind_all("<Button-4>", lambda e: self._scroll(-1))  # Linux
        self.bind_all("<Button-5>", lambda e: self._scroll(1))

        hint = "Noch kein Skript geladen.\nWähle eine .py-Datei mit argparse und klicke auf 'Laden'."
        self._show_in_canvas(ttk.Label(self.canvas, text=hint, foreground="#888", padding=30, justify="center"))

    def _show_in_canvas(self, widget: tk.Widget):
        """Inhalt des Formularbereichs ersetzen"""
        old = self.canvas.itemcget(self.form_id, "window")
        self.canvas.itemconfigure(self.form_id, window=widget)
        if old:
            self.nametowidget(old).destroy()
        widget.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")), add="+")
        self.canvas.yview_moveto(0.0)

    def _scroll(self, step: int):
        if self.canvas.yview() != (0.0, 1.0):  # nur, wenn nicht alles sichtbar ist
            self.canvas.yview_scroll(step, "units")

    # ----------------------------------------------------------- Laden ----
    def _browse_script(self):
        path = filedialog.askopenfilename(
            parent=self, title="Python-Skript wählen", filetypes=[("Python-Dateien", "*.py")], initialdir=os.getcwd()
        )
        if path:
            self.path_var.set(path)
            self._load_script()

    def _load_script(self, _event=None):
        path = self.path_var.get().strip()
        if not os.path.isfile(path):
            messagebox.showwarning("Fehler", f"Skript nicht gefunden: {path}", parent=self)
            return
        try:
            parser = extract_parser(path)
        except Exception as e:
            messagebox.showerror("Parser konnte nicht extrahiert werden", str(e), parent=self)
            return

        self.script_path = path
        self.form = ArgForm(self.canvas, parser, on_change=self._update_preview)
        self._show_in_canvas(self.form)
        if self.process is None:
            self.run_btn.configure(state="normal")
        self.status_var.set(f"Geladen: {os.path.basename(path)} ({len(self.form.fields)} Argument(e) gefunden)")
        self._update_preview()

    # ------------------------------------------------------- Vorschau ----
    def _command(self) -> List[str]:
        return [sys.executable, self.script_path, *self.form.build_argv()]

    def _update_preview(self, *_):
        """Befehlsvorschau bei jeder Änderung aktualisieren"""
        try:
            self.preview_var.set(shlex.join(self._command()))
            self.cmd_preview.configure(foreground="")
        except ValueError as e:
            self.preview_var.set(str(e))
            self.cmd_preview.configure(foreground="#b00")

    # --------------------------------------------------------- Ausführen ----
    def _run_script(self):
        try:
            cmd = self._command()
        except ValueError as e:
            messagebox.showwarning("Eingabe unvollständig", str(e), parent=self)
            return

        print("Starte ", shlex.join(cmd), flush=True)
        self.process = subprocess.Popen(cmd)
        self.run_btn.configure(state="disabled")
        self.status_var.set(f"{os.path.basename(self.script_path)} läuft ...")
        self.after(200, self._check_process)

    def _check_process(self):
        """auf Ende des Skripts warten, ohne das Fenster zu blockieren"""
        code = self.process.poll()
        if code is None:
            self.after(200, self._check_process)
            return
        self.process = None
        self.run_btn.configure(state="normal")
        self.status_var.set(
            "Skript beendet." if code == 0 else f"Skript mit Fehlercode {code} beendet, siehe Terminal."
        )


def main():
    # set (default) input file
    if len(sys.argv) > 1:
        script = sys.argv[1]
    else:
        script = default_script

    print(f" script {sys.argv[0]}: wrapping {script} with GUI ...")
    MainWindow(script).mainloop()


if __name__ == "__main__":  # --------------------------------------
    default_script = "ClusterSummary.py"
    main()
