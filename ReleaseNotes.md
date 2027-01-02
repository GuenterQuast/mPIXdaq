# Release Notes for mPIXdaq

## [1.0.0] - 2026-01-06

## initial production release


## towards [1.0.1]

  - added example of bad-pixel list  
     (sn2897_badpixels.txt) for device with serial number 2897
  - added analysis prescaling
  - miniPIX readout in callback speeds up data acquisition
  - added Advacam .clog as possible input format  
  - reading from files now sequential for .yml, .txt and .clog
  - added decoder for mPIX cluster files
  - added Paused state
  - added simple GUI and option to remove keyboard control
  - run time (-t option) now refers to live time (not wall-clock time)
  - added an educator's guide
  - added library physics_tool to calculate energy deposits in matter
  - some additions (dE/dx studies) in Jupyter notebook
  - added module mpixhelpers and moved fileDecoders, bhist and scatter plot
 
## towards [1.1.0]  1.1.0rc0 and 1.1.0rc1

  - based on API 1.8.5 (released 2026/03/09)
  - supports shared memory (needs Python vers. >= 3.8)
  - fixed single pixel statistics in graphical display
  - added data samples for analysis
  - store time stamp for empty frames
  - added status field to graphics display 
  - refinements to analysis notebook
  - added section on advanced experiments to EducatorsGuide
  - added tracking of sensor temperature in graphics window

## [1.1.0] - 2026-05-17
  release for Advacam SDK v1.8.5 and Python 3.12 for Windows

## [1.1.1] - 2026-07-13
  - fixed width and height of cluster bounding box
  - added analysis/ClusterSummary.py to read and analyze cluster files
  - added grun_mpixDAQ.py and argparse_tk_gui.py for start via gui
  - improved documentation and README_de.md and Anleitung.md in German
  - moved Docu to doc/
  
## [1.1.2] - 26-11-28
  - added Pause/Resume and End buttons to graphics window

## [1.2.0] 
  - based on release 1.8.6 of ADVACAM SDK (2026-11-19)
  - removed acq_count from parameter list - purely internal now
  - work-around for daq blocking on RaspberryPi/Debian13: call-back only
    for short exposure times <0.51 s
  - added total count of alpha, beta and gamma

## towards [1.2.1]  1.2.1rc0 and 1.2.1rc1
  - fixed orientation angle of clusters: 0 = along x-axis, pi/2 = along y-axis
  - live display: single pixels are now counted and histogrammed individually
  - live display: definition of alphas now identical to clusterReader
  - input from .clog, .txt, .pmf and .npy: exposure time per frame is taken from option -a
    and used for time stamps; empty frames and the last frame in .clog files are no longer lost
  - pixel energies are rounded to integer keV instead of truncated
  - fixed writing and reading of .npy, reading of .zip and masking of bad pixels for .npy input
  - fixed program hanging after <ctrl C> or errors of the miniPIX, and high CPU load when paused
  - clusterReader uses the safe yaml loader
  - Intel Macs: clear message instead of loading Linux libraries
  - added missing dependency pandas and tests (run with: python -m pytest)
  - paused mode now keeps graphics window active, also if not in foreground
  - unique color codes for alpha (red), beta (blue) and gamma (yellow)
  - config file read from factory 
  - class frameAnalyzer moved to new module analysis.py (import from mpixdaq.mpixdaq still works)
  - faster search for clusters in frames, results unchanged
  - new module fileio.py with common access to input files for runDAQ and frameReader
  - option -r now also accepts .npz and .yaml, files with clusters may also be .yaml or .zip
  - selection of alpha, beta, gamma and muon signatures now defined only once, in function analysis.classify();
    live display: beta and gamma counts now agree with clusterReader (gamma: up to 4 pixels instead of single
    pixels only), clusters not belonging to any class are shown as "other"
  - clean-up: removed duplicate files (example data BlackForestStone.yml.gz now only in mpixdaq/data/, libminipix.so
    for arm64), added .gitignore
  - analysis/grun.py now uses Tcl/Tk, PyQt5 is no longer required
  - option -r also finds example data provided with the package, e.g. -r data/BlackForestStone.yml.gz
  - ending mPIXdaq proceeds trough paused mode to keep graphics window active
  - refactoring of code: new sub-modules analysis and fileio 
  - clean-up of repository by streamlining history: requires 'clone' instead of 'pull' to update

### changes in 1.2.1rc1 with respect to 1.2.1rc0
  - bad pixels specified with option -b are now also stored in the headers of output files
  - files with a list of only one bad pixel (option -b) can now be read again
  - unsupported file formats for option -w now lead to a clear error message at program start
  - writing of frame and cluster files moved to fileio.py (classes frameWriter and clusterWriter),
    reading of cluster files by clusterReader now uses function fileio.read_clusters()
  - option -f now respects the directory given with the file name
  - static methods of frameAnalyzer to write files (write_csv, write_clusters, cluster_record, write_csvheader and
    write_clusterheader) removed, replaced by class fileio.clusterWriter
  - unexpected errors during data acquisition are now reported with full information (traceback)
  - Linux: Qt graphics uses xcb to avoid wayland warnings, unless QT_QPA_PLATFORM is set by the user
  - code clean-up based on linting with ruff

### changes with respect to 1.2.1rc1
  - new script analysis/mpix_deadtime.py to measure frame rate and dead time of the miniPIX read-out
