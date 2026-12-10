# rage-visualsettings: where a RAGE title reads its visual settings table

`vs_scan.py <exe> <visualsettings.txt> <out.csv>` maps every key of the title's
visual settings table (a `key value # comment` text file the user extracts from
their own game data) to the code that reads it: the call site, the getter, the
default the code passes when the key is missing, and the global the value is
stored to. Keys are found as the lower-case one-at-a-time hash passed in `ecx`
to the getter; the getter is the most common call target of those sites.

Nothing of the game is in this folder: names and values come from the user's
files. The output CSV holds game data; keep it private.

Limits: keys whose name the code builds at run time from a format string
(`prefix%s.suffix`) are not seen statically; they are listed with empty code
columns. A run-time hook on the getter sees those too.

Needs `pip install capstone pefile`.
