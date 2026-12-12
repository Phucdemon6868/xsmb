"""Theoretical baseline under independent, uniform 2-digit results."""
N_RESULTS = 27
P0 = 1 - 0.99 ** N_RESULTS              # P(number appears at least once)
E0 = N_RESULTS / 100                    # expected occurrences per draw
P0_TWICE = 1 - 0.99 ** N_RESULTS - N_RESULTS * 0.01 * 0.99 ** (N_RESULTS - 1)
P0_SPECIAL = 0.01
# Found in the data (post hoc): the 4 giai bay values never repeat within a draw.
P0_STRUCTURAL = 1 - 0.99 ** 23 * 0.96
