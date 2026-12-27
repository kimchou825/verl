/* Choose the least loaded eligible relay independently at each source GPU.
   Process tokens with fewer choices first. Ties prefer the lowest local rank. */
#include <stdint.h>

void select_relay(const uint8_t *mask, int n, uint8_t *relay) {
    int received[8] = {0};
    for (int k = 1; k <= 8; ++k) {
        for (int i = 0; i < n; ++i) {
            unsigned ranks = mask[i];
            if (__builtin_popcount(ranks) != k) continue;
            int best = __builtin_ctz(ranks);
            for (ranks &= ranks - 1; ranks; ranks &= ranks - 1) {
                int r = __builtin_ctz(ranks);
                if (received[r] < received[best]) best = r;
            }
            relay[i] = best;
            ++received[best];
        }
    }
}
