/* Bankroll simulator. One path = one virtual player following one staking rule. */
#include <math.h>
/* mode: 0 fixed, 1 percent of balance, 2 martingale, 3 reverse martingale, 4 adaptive
   out per path: final balance, lowest, highest, max drawdown, days played */
void sim(int paths, int days, const int *idx, int legs, const double *ret /* legs x pool */, int pool,
         const int *tickets, const double *unit, const double *weight,
         double f, int mode, double mult, double stop_loss, double take_profit, double start,
         double *out, double *curve /* days, first path only; may be 0 */)
{
    for (int p = 0; p < paths; p++) {
        double bal = start, lo = start, hi = start, dd = 0, peak = start;
        int losses = 0, wins = 0, played = 0, stopped = 0;
        for (int t = 0; t < days; t++) {
            if (!stopped) {
                int d = idx[p * days + t];
                double s;
                if (mode == 0) s = f * start;
                else if (mode == 1) s = f * bal;
                else if (mode == 2) s = f * start * pow(mult, losses < 7 ? losses : 7);
                else if (mode == 3) s = f * start * pow(mult, wins < 4 ? wins : 4);
                else s = f * bal * (bal < 0.8 * peak ? 0.5 : 1.0) * (wins > 0 ? 1.5 : 1.0);
                if (s > bal) s = bal;
                double staked = 0, back = 0;
                for (int k = 0; k < legs; k++) {
                    double one = floor(s * weight[k] / tickets[k] / unit[k]) * unit[k];
                    double all = one * tickets[k];
                    staked += all;
                    back += all * ret[k * pool + d];
                }
                if (staked > 0) {
                    bal += back - staked;
                    played++;
                    if (back > staked) { wins++; losses = 0; } else { losses++; wins = 0; }
                    if (bal > peak) peak = bal;
                    if (bal > hi) hi = bal;
                    if (bal < lo) lo = bal;
                    double now = 1 - bal / peak;
                    if (now > dd) dd = now;
                }
                if (stop_loss < 1 && bal <= start * (1 - stop_loss)) stopped = 1;
                if (take_profit > 0 && bal >= start * (1 + take_profit)) stopped = 1;
            }
            if (curve && p == 0) curve[t] = bal;
        }
        double *o = out + p * 5;
        o[0] = bal; o[1] = lo; o[2] = hi; o[3] = dd; o[4] = played;
    }
}
