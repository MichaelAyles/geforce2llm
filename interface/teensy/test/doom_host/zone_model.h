// A model of the Teensy's Doom zone for the host test (zone_model.c)
#pragma once

extern int zm_on;
void zm_init(int region1, int region2);         // bytes: RAM2's block, the RAM1 left over (0: none)
void zm_stats(int *locked, int *peak, int *free_or_purgeable, int *largest_free, int *total);
void zm_report(void);
