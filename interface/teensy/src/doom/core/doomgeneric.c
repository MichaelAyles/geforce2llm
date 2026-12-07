#include <stdio.h>

#include "m_argv.h"

#include "doomgeneric.h"

pixel_t* DG_ScreenBuffer = NULL;

void M_FindResponseFile(void);
void D_DoomMain (void);


void doomgeneric_Create(int argc, char **argv)
{
	// save arguments
    myargc = argc;
    myargv = argv;

	M_FindResponseFile();

	// geforce2llm: no 32-bit screen buffer (it would take 1 MB): the 8-bit path (i_video.c) hands the platform
	// I_VideoBuffer, 320x200 palette indices, and the palette (dg_palette).
	DG_ScreenBuffer = NULL;

	DG_Init();

	D_DoomMain ();
}

