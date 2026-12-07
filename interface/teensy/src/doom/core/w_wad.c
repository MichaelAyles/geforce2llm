//
// Copyright(C) 1993-1996 Id Software, Inc.
// Copyright(C) 2005-2014 Simon Howard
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
// DESCRIPTION:
//	Handles WAD file header, directory, lump I/O.
//




// geforce2llm (Teensy port): one WAD, memory-mapped (w_file.c), no lump cache. lumpinfo[] *is* the WAD's own
// directory in flash (lumpinfo_t has the on-disk filelump_t layout), W_CacheLumpNum returns a pointer into the
// mapped image and W_ReleaseLumpNum does nothing, so lumps cost no RAM at all. The name hash uses 16-bit lump
// numbers (4 bytes a lump). The image must keep every lump 4-byte aligned (the packer in wad_image.c pads them to
// 8): the code casts lumps to structs of shorts and ints.

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "doomtype.h"

#include "config.h"
#include "d_iwad.h"
#include "i_swap.h"
#include "i_system.h"
#include "i_video.h"
#include "m_misc.h"
#include "z_zone.h"

#include "w_wad.h"

typedef struct
{
    // Should be "IWAD" or "PWAD".
    char		identification[4];
    int			numlumps;
    int			infotableofs;
} PACKEDATTR wadinfo_t;

//
// GLOBALS
//

// Location of each lump on disk: the directory, in place.
lumpinfo_t *lumpinfo;
unsigned int numlumps = 0;

static wad_file_t *the_wad;

// Hash table for fast lookups: first lump of each chain, next lump in the chain (0xFFFF ends a chain)
#define NO_LUMP 0xFFFF
static unsigned short *lumphash;
static unsigned short *lumpnext;

// Hash function used for lump names.
unsigned int W_LumpNameHash(const char *s)
{
    // This is the djb2 string hash function, modded to work on strings
    // that have a maximum length of 8.

    unsigned int result = 5381;
    unsigned int i;

    for (i=0; i < 8 && s[i] != '\0'; ++i)
    {
        result = ((result << 5) ^ result ) ^ toupper((int)s[i]);
    }

    return result;
}

//
// W_AddFile
// Only one WAD, memory-mapped, can be added.
//
wad_file_t *W_AddFile (char *filename)
{
    wadinfo_t header;
    wad_file_t *wad_file;

    if (the_wad != NULL)
    {
        printf(" %s: only one WAD (the image in flash) is supported\n", filename);
        return NULL;
    }

    wad_file = W_OpenFile(filename);

    if (wad_file == NULL || wad_file->mapped == NULL)
    {
        printf (" couldn't open %s\n", filename);
        return NULL;
    }

    W_Read(wad_file, 0, &header, sizeof(header));

    if (strncmp(header.identification,"IWAD",4))
    {
        // Homebrew levels?
        if (strncmp(header.identification,"PWAD",4))
        {
            I_Error ("Wad file %s doesn't have IWAD "
                     "or PWAD id\n", filename);
        }
    }

    header.numlumps = LONG(header.numlumps);
    header.infotableofs = LONG(header.infotableofs);

    if (header.numlumps <= 0 || header.numlumps >= NO_LUMP
     || (header.infotableofs & 3) != 0
     || (unsigned)header.infotableofs + header.numlumps * sizeof(lumpinfo_t) > wad_file->length)
    {
        I_Error("W_AddFile: bad directory (%i lumps at %i)", header.numlumps, header.infotableofs);
    }

    lumpinfo = (lumpinfo_t *)(wad_file->mapped + header.infotableofs);
    numlumps = header.numlumps;
    the_wad = wad_file;

    lumphash = NULL;

    return wad_file;
}

//
// W_NumLumps
//
int W_NumLumps (void)
{
    return numlumps;
}

//
// W_CheckNumForName
// Returns -1 if name not found.
//

int W_CheckNumForName (char* name)
{
    int i;

    // Do we have a hash table yet?

    if (lumphash != NULL)
    {
        int hash;

        // We do! Excellent.

        hash = W_LumpNameHash(name) % numlumps;

        for (i = lumphash[hash]; i != NO_LUMP; i = lumpnext[i])
        {
            if (!strncasecmp(lumpinfo[i].name, name, 8))
            {
                return i;
            }
        }
    }
    else
    {
        // We don't have a hash table generate yet. Linear search :-(
        //
        // scan backwards so patch lump files take precedence

        for (i=numlumps-1; i >= 0; --i)
        {
            if (!strncasecmp(lumpinfo[i].name, name, 8))
            {
                return i;
            }
        }
    }

    // TFB. Not found.

    return -1;
}

//
// W_GetNumForName
// Calls W_CheckNumForName, but bombs out if not found.
//
int W_GetNumForName (char* name)
{
    int	i;

    i = W_CheckNumForName (name);

    if (i < 0)
    {
        I_Error ("W_GetNumForName: %s not found!", name);
    }

    return i;
}

//
// W_LumpLength
// Returns the buffer size needed to load the given lump.
//
int W_LumpLength (unsigned int lump)
{
    if (lump >= numlumps)
    {
	I_Error ("W_LumpLength: %i >= numlumps", lump);
    }

    return LONG(lumpinfo[lump].size);
}

//
// W_ReadLump
// Loads the lump into the given buffer,
//  which must be >= W_LumpLength().
//
void W_ReadLump(unsigned int lump, void *dest)
{
    int c;
    lumpinfo_t *l;

    if (lump >= numlumps)
    {
	I_Error ("W_ReadLump: %i >= numlumps", lump);
    }

    l = lumpinfo+lump;

    c = W_Read(the_wad, LONG(l->position), dest, LONG(l->size));

    if (c < LONG(l->size))
    {
	I_Error ("W_ReadLump: only read %i of %i on lump %i",
		 c, LONG(l->size), lump);
    }
}

//
// W_CacheLumpNum
//
// Returns a pointer to the lump, in the memory-mapped image: nothing is loaded, nothing is cached, the tag is
// ignored. The lump is read-only (flash): code must copy what it changes.
//
void *W_CacheLumpNum(int lumpnum, int tag)
{
    (void)tag;

    if ((unsigned)lumpnum >= numlumps)
    {
	I_Error ("W_CacheLumpNum: %i >= numlumps", lumpnum);
    }

    return the_wad->mapped + LONG(lumpinfo[lumpnum].position);
}

//
// W_CacheLumpName
//
void *W_CacheLumpName(char *name, int tag)
{
    return W_CacheLumpNum(W_GetNumForName(name), tag);
}

//
// Release a lump: nothing to do for a memory-mapped lump.
//
void W_ReleaseLumpNum(int lumpnum)
{
    if ((unsigned)lumpnum >= numlumps)
    {
	I_Error ("W_ReleaseLumpNum: %i >= numlumps", lumpnum);
    }
}

void W_ReleaseLumpName(char *name)
{
    W_ReleaseLumpNum(W_GetNumForName(name));
}

// Generate a hash table for fast lookups
void W_GenerateHashTable(void)
{
    unsigned int i;

    // Free the old hash table, if there is one
    if (lumphash != NULL)
    {
        Z_Free(lumphash);
        lumphash = NULL;
    }

    // Generate hash table
    if (numlumps > 0)
    {
        lumphash = Z_Malloc(sizeof(unsigned short) * numlumps * 2, PU_STATIC, NULL);
        lumpnext = lumphash + numlumps;
        memset(lumphash, 0xFF, sizeof(unsigned short) * numlumps);

        // insert backwards, so a chain lists the later lump (which takes precedence) first
        for (i=0; i<numlumps; ++i)
        {
            unsigned int hash;

            hash = W_LumpNameHash(lumpinfo[i].name) % numlumps;

            // Hook into the hash table
            lumpnext[i] = lumphash[hash];
            lumphash[hash] = i;
        }
    }

    // All done!
}

// Lump names that are unique to particular game types. This lets us check
// the user is not trying to play with the wrong executable, eg.
// chocolate-doom -iwad hexen.wad.
static const struct
{
    GameMission_t mission;
    char *lumpname;
} unique_lumps[] = {
    { doom,    "POSSA1" },
    { heretic, "IMPXA1" },
    { hexen,   "ETTNA1" },
    { strife,  "AGRDA1" },
};

void W_CheckCorrectIWAD(GameMission_t mission)
{
    int i;
    int lumpnum;

    for (i = 0; i < arrlen(unique_lumps); ++i)
    {
        if (mission != unique_lumps[i].mission)
        {
            lumpnum = W_CheckNumForName(unique_lumps[i].lumpname);

            if (lumpnum >= 0)
            {
                I_Error("\nYou are trying to use a %s IWAD file with "
                        "the %s%s binary.\nThis isn't going to work.\n"
                        "You probably want to use the %s%s binary.",
                        D_SuggestGameName(unique_lumps[i].mission,
                                          indetermined),
                        PROGRAM_PREFIX,
                        D_GameMissionString(mission),
                        PROGRAM_PREFIX,
                        D_GameMissionString(unique_lumps[i].mission));
            }
        }
    }
}

