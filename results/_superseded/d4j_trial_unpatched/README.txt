SUPERSEDED - do not report.
Stage-6 trial run with the ORIGINAL aisqa/runners/java_utils.py (before patch 0001):
methods of nested/anonymous classes shared ids (e.g. 13 methods of Lang-8 had the same
ground-truth id), so labels, DPA training data and TGA targets were wrong for Lang-8/9/10.
The run was also going to abort at Lang-2 (deprecated in Defects4J v3.0.1).
Stopped manually on 2026-11-29 after bugs 8..5. Kept only as evidence for the fix.
