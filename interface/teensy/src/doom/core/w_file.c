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
//	WAD I/O functions.
//

// geforce2llm (Teensy port): there is no file system. The one WAD is a memory-mapped image (on the Teensy, a
// region of the QSPI program flash at 0x60000000+; in the host test, a read-only mmap'd buffer) that the platform
// hands over before D_DoomMain runs (dg_wad / dg_wad_size, doom_platform.h). Every lump is used in place.

#include <stdio.h>
#include <string.h>

#include "config.h"
#include "doomtype.h"
#include "w_file.h"
#include "doom_platform.h"

static size_t Flash_Read(wad_file_t *wad, unsigned int offset, void *buffer, size_t buffer_len)
{
    if (offset >= wad->length)
        return 0;
    if (buffer_len > wad->length - offset)
        buffer_len = wad->length - offset;
    memcpy(buffer, wad->mapped + offset, buffer_len);
    return buffer_len;
}

static void Flash_Close(wad_file_t *wad)
{
    (void)wad;
}

static wad_file_class_t flash_wad_file = { NULL, Flash_Close, Flash_Read };
static wad_file_t flash_wad;

wad_file_t *W_OpenFile(char *path)
{
    (void)path;                         // whatever the name, it is the image in flash
    if (dg_wad == NULL)
        return NULL;
    flash_wad.file_class = &flash_wad_file;
    flash_wad.mapped = (byte *)dg_wad;
    flash_wad.length = dg_wad_size;
    return &flash_wad;
}

void W_CloseFile(wad_file_t *wad)
{
    wad->file_class->CloseFile(wad);
}

size_t W_Read(wad_file_t *wad, unsigned int offset,
              void *buffer, size_t buffer_len)
{
    return wad->file_class->Read(wad, offset, buffer, buffer_len);
}
