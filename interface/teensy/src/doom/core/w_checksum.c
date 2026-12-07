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
//       Generate a checksum of the WAD directory.
//

// geforce2llm (Teensy port): the WAD is a single image in memory-mapped flash and there is no network
// game, so the directory checksum (sent to netgame peers) is all zeros. sha1.c is not built.

#include <string.h>

#include "sha1.h"
#include "w_checksum.h"

void W_Checksum(sha1_digest_t digest)
{
    memset(digest, 0, sizeof(sha1_digest_t));
}
