RACING AI CREATOR    /    BETA 1
Windows x64, .NET Framework 4.8     •     English and Russian

1. Extract the whole ZIP to a short local folder. Keep the files together.
2. Open Racing AI Creator.exe. It is unsigned. Use a trusted copy and check
   the original ZIP digest through a separate trusted channel before opening.
3. Approve the per-user runtime setup once. Wait for the example to appear.
4. Try Calculate and save ZIP. Choose a NEW file outside the program folder.
5. Open CSV to try your own closed line. Move over the speed trace to see
   the matching station on the map. Coral means slowing faster than 1 m/s².

WHAT IT DOES
Estimate speed and time on a line you supply. Compare the same line at
different grip settings, identify tight bends and review deceleration zones.
A generic reference car is used throughout. No game installation, game files,
editor, simulator, native export or racing-line optimization is included.
The output is an analysis archive. It cannot be installed into a game.

YOUR CSV
See Example.csv, a synthetic closed circuit drawn from trigonometric curves.
Use UTF-8. First row x,y,z and then comma-separated numbers with a decimal
point, in metres. Y points up. Put 24 to 50000 stations in driving order,
one lap only, preferably 1 to 5 m apart. Keep at least 0.05 m horizontal
distance between points. Maximum segment 25 m, grade 50%, turn 90 degrees,
closing segment at most four median steps. Limit 8 MiB. The first point
may be repeated once at the end. Use a smooth, densely sampled line.
A discontinuity or noisy heights will change the estimated accelerations.

READING RESULTS
profile.csv records distance, input coordinates, speed in km/h, time from
the start, longitudinal acceleration and a deceleration flag per outgoing
segment. The last segment closes the loop. The flag is not a brake command.
report.json includes total lap time, warnings, version, grip, input digest,
speed range and periodic speed residual. Do not share reports containing
track geometry without the author's permission. There are no uploads.
The program never modifies your source CSV or overwrites a previous ZIP.

MODEL AND LIMITS
The periodic quasi-steady solver estimates curvature from adjacent segments.
The reference car has 800 kg mass, 200 kW constant power, no aerodynamic
forces or hybrid system, base grip 1.0, rolling resistance 0.012, level
crossfall and no traffic. Grades and crests affect the result. Solver speed
limits are 2 and 140 m/s. Grip scales tyre friction. A projected lap is a
comparison tool, not a measured lap, driver simulation or safety assessment.
The example at grip 1.0 has 600 points and takes about 36.054 s.

SETUP AND TROUBLESHOOTING
The first launch needs up to 46.1 MB of HTTPS downloads and free local
space for a per-user installation. No administrator access or global Python
setup is needed. The program can then run offline. Windows still applies
your system's normal security policies. Do not disable them.

For offline setup, obtain the two original files at the URLs in
dependencies.json yourself. Keep the exact filenames. Place both files in
a folder named Offline beside the EXE before starting. Creator checks sizes
and SHA-256 before extraction. A damaged local file stops setup. To reset
the runtime, close Creator and remove only its own installation folder
under %LOCALAPPDATA%\Racing AI Creator. To uninstall, remove that cache
and your extracted Creator folder. Preserve your own inputs and results.

To test after installation, open Command Prompt in an empty writable folder.
Run the full quoted path of Racing AI Creator.exe followed by --check.
It exercises both languages and writes Example-profile.zip. Send just the
error text, program version and reproduction steps after removing private
paths. No game resources or private tracks are needed.

LICENSE AND DEPENDENCIES
Creator code, synthetic example and launcher source are supplied under MIT.
Keep LICENSE.txt with copies. CHECKSUMS.sha256 covers all other ZIP entries.
The EXE is an original launcher compiled with the system C# compiler. It
has no bundled interpreter, numerical binaries, native solver or game code.

Windows supplies .NET Framework under its own terms. The two optional
download locations and checksums are recorded in dependencies.json.
Python software is under PSF terms with separate incorporated licenses.
https://www.python.org/psf/license/
See LICENSE.txt and component notices in the downloaded Python directory.
NumPy is BSD-licensed with separate bundled component terms.
https://numpy.org/doc/stable/license.html
See Lib/site-packages/numpy-2.5.3.dist-info/licenses in the installed
runtime for the wheel's complete notices including numerical libraries.
These dependencies have their own terms. Transfer the unchanged Creator
ZIP only, without local caches, downloaded files or private track outputs.
