# Exploratory follow-up

The main screen suggested an early learning benefit from warmup without recurrent sustained loss spikes. Reuse the same three seeds and the beta1 0.90 baseline. Compare validation CE and accuracy after 225 and 675 steps. These are post-screen comparisons, not an independent confirmation.

* Arm 2 uses a constant 113/225 of peak through step 225, matching the LR sum of the one-epoch ramp (arm 1). Identical LR sums do not equate adaptive step norms or noise.
* Arm 3 exchanges zero-based intervals [0,32) and [161,193) in the 225-step ramp, preserving the full LR multiset, end of the ramp and subsequent trajectory of scheduled rates. A drop in performance would implicate temporal order, including the introduced jumps. It cannot isolate an effect of the first 32 steps alone.
* Arm 4 uses a linear 32-step warmup followed by the peak through step 225. It tests a simple shorter schedule. Its sum differs from the full ramp.

All other settings, including batches and the cosine tail, stay fixed. Reuse the cold (arm 0) and full warmup results. Look for consistent paired signs, do not tune or declare a new method from this pilot.
