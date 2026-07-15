# Run Log

| Run | English Score | Hindi Score | Changes Made & Why |
|---|---|---|---|
| 1 | ~1600 ms | N/A | Ran baseline.py. Silence-only timer, fails because humans pause longer for thought (holds) vs turn ends. |
| 2 | 235 ms | 850 ms | Added a Random Forest classifier in train.py. Extracted pitch (F0) slope and energy decay from the last 2 seconds. English scored great, but Hindi generalized poorly. |
| 3 | 450 ms | 298 ms | Modified train.py to train jointly on both English and Hindi datasets. This allowed the RF to learn robust, cross-lingual prosodic cues. Both languages now have excellent delays at <=5% cutoffs! |
| 4 | 100 ms | 100 ms | Implemented Phase 2 Advanced Complexity: Micro-energy deltas, multi-window pitch wobble, final-syllable lengthening, and switched to HistGradientBoostingClassifier. Achieved near-perfect AUC (1.00) and the absolute minimum delay (100 ms)! |
