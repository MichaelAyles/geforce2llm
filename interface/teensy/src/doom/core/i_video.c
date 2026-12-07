// Emacs style mode select   -*- C++ -*- 
//-----------------------------------------------------------------------------
//
// $Id:$
//
// Copyright (C) 1993-1996 by id Software, Inc.
//
// This program is free software; you can redistribute it and/or
// modify it under the terms of the GNU General Public License
// as published by the Free Software Foundation; either version 2
// of the License, or (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// $Log:$
//
// DESCRIPTION:
//	DOOM graphics stuff for X11, UNIX.
//
//-----------------------------------------------------------------------------

// geforce2llm (Teensy port): 8-bit (palettised) video only. Doom draws into I_VideoBuffer (320x200, one palette
// index a pixel, a static array: on the Teensy it lands in DTCM, the fastest RAM, which the renderer writes all the
// time); I_FinishUpdate hands it to the platform (DG_DrawFrame), which sends what changed to the card's 8-bit
// framebuffer. I_SetPalette keeps the gamma-corrected 8-bit RGB palette in dg_palette[] and raises
// dg_palette_changed; the platform loads it into the VGA DAC. There is no 32-bit DG_ScreenBuffer.

#include "config.h"
#include "v_video.h"
#include "m_argv.h"
#include "d_event.h"
#include "d_main.h"
#include "i_video.h"
#include "i_system.h"
#include "z_zone.h"

#include "tables.h"
#include "doomkeys.h"

#include "doomgeneric.h"
#include "doom_platform.h"

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

int usemouse = 0;

void I_GetEvent(void);

// The screen buffer; this is modified to draw things to the screen
static byte video_buffer[SCREENWIDTH * SCREENHEIGHT] __attribute__((aligned(32)));
byte *I_VideoBuffer = NULL;

// The palette, 8 bits per component after gamma correction, and whether it changed since the platform last
// loaded it into the DAC.
byte dg_palette[256 * 3];
volatile int dg_palette_changed;

// If true, game is running as a screensaver
boolean screensaver_mode = false;

// Flag indicating whether the screen is currently visible:
// when the screen isnt visible, don't render the screen
boolean screenvisible;

// Mouse acceleration (unused: no mouse)
float mouse_acceleration = 2.0;
int mouse_threshold = 10;

// Gamma correction level to use
int usegamma = 0;

void I_InitGraphics (void)
{
    I_VideoBuffer = video_buffer;
    memset(video_buffer, 0, sizeof(video_buffer));
    screenvisible = true;

    extern void I_InitInput(void);
    I_InitInput();
}

void I_ShutdownGraphics (void)
{
}

void I_StartFrame (void)
{
}

void I_StartTic (void)
{
	I_GetEvent();
}

void I_UpdateNoBlit (void)
{
}

//
// I_FinishUpdate
//
void I_FinishUpdate (void)
{
	DG_DrawFrame();
}

//
// I_ReadScreen
//
void I_ReadScreen (byte* scr)
{
    memcpy (scr, I_VideoBuffer, SCREENWIDTH * SCREENHEIGHT);
}

//
// I_SetPalette
//
void I_SetPalette (byte* palette)
{
    int i;

    for (i = 0; i < 256 * 3; ++i)
    {
        dg_palette[i] = gammatable[usegamma][palette[i]];
    }

    dg_palette_changed = 1;
}

// Given an RGB value, find the closest matching palette index.

int I_GetPaletteIndex (int r, int g, int b)
{
    int best, best_diff, diff;
    int i;

    best = 0;
    best_diff = INT_MAX;

    for (i = 0; i < 256; ++i)
    {
        int dr = r - dg_palette[3 * i], dg = g - dg_palette[3 * i + 1], db = b - dg_palette[3 * i + 2];

        diff = dr * dr + dg * dg + db * db;

        if (diff < best_diff)
        {
            best = i;
            best_diff = diff;
        }

        if (diff == 0)
        {
            break;
        }
    }

    return best;
}

void I_BeginRead (void)
{
}

void I_EndRead (void)
{
}

void I_SetWindowTitle (char *title)
{
	DG_SetWindowTitle(title);
}

void I_GraphicsCheckCommandLine (void)
{
}

void I_SetGrabMouseCallback (grabmouse_callback_t func)
{
}

void I_EnableLoadingDisk(void)
{
}

void I_BindVideoVariables (void)
{
}

void I_DisplayFPSDots (boolean dots_on)
{
}

void I_CheckIsScreensaver (void)
{
}
