#!/usr/bin/env python3
"""Talk to the GeForce over the FPGA's PCI host (interface/fpga), through JTAG Sources and Probes.

  agp.py status              power / reset / ready state of the card
  agp.py id                  config read of register 0x00: vendor and device ID
  agp.py cfg [REG ...]       config reads (default: the first 0x40 bytes of the header)
  agp.py reset               pulse the card's RST# (200 ms low, then ~1 s before it is ready again)

One quartus_stp session (in the raetro/quartus container) stays open for the whole run; each transaction is
a handful of JTAG scans, a few ms each.

Board fault guard: AD2 and AD4 are shorted on the current board (fpga/shorttest, A62/A63). Until that is fixed
the tool refuses any transaction in which the FPGA would drive those two lines to different levels, and marks
read data where the card's bits 2 and 4 could have fought. Pass --ad2-ad4-fixed once the bridge is gone.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

IMAGE = os.environ.get("QUARTUS_IMAGE", "docker.io/raetro/quartus:21.1.1")
SRC_W, PROBE_W = 74, 64
CMD = dict(io_read=0x2, io_write=0x3, mem_read=0x6, mem_write=0x7, cfg_read=0xA, cfg_write=0xB)
STATUS = {0: "ok", 1: "master abort (no DEVSEL#)", 2: "retry / disconnect without data", 3: "target abort",
          4: "timeout (no TRDY# in 64 clocks)"}
NV_DEVICES = {0x0110: "GeForce2 MX/MX 400", 0x0111: "GeForce2 MX 100/200", 0x0112: "GeForce2 Go",
              0x0113: "Quadro2 MXR/EX/Go"}


class JtagLink:
    """A persistent quartus_stp -s session in a container, with the PCIH Sources and Probes instance open."""

    def __init__(self, verbose=False):
        engine = shutil.which("docker") or shutil.which("podman")
        if not engine:
            sys.exit("need docker or podman for the Quartus container")
        self.verbose = verbose
        self.p = subprocess.Popen(
            [engine, "run", "-i", "--rm", "--privileged", "-v", "/dev/bus/usb:/dev/bus/usb", IMAGE, "quartus_stp", "-s"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        out = self.tcl("""set hw [lindex [get_hardware_names] 0]
set dev [lindex [get_device_names -hardware_name $hw] 0]
set inst -1
foreach i [get_insystem_source_probe_instance_info -hardware_name $hw -device_name $dev] {
  if {[lindex $i 3] eq "PCIH"} { set inst [lindex $i 0] }
}
puts "INST=$inst DEV=$dev"
if {$inst >= 0} { start_insystem_source_probe -hardware_name $hw -device_name $dev }""")
        line = next((l[l.index("INST="):] for l in out if "INST=" in l), "")
        if not line or line.startswith("INST=-1"):
            self.close()
            sys.exit("no PCIH instance on the JTAG chain: load the interface build (make -C interface/fpga program)\n"
                     + "\n".join(out[-10:]))
        self.src = 0

    def tcl(self, script):
        # quartus_stp -s reads one command per line; send line by line and end with a marker
        for line in script.strip().splitlines():
            self.p.stdin.write(line + "\n")
        self.p.stdin.write('puts "@@DONE@@"\n')
        self.p.stdin.flush()
        out = []
        while True:
            l = self.p.stdout.readline()
            if not l:
                raise RuntimeError("quartus_stp exited:\n" + "".join(out[-20:]))
            if "@@DONE@@" in l and "puts" not in l:
                break
            if self.verbose:
                print("  stp:", l.rstrip())
            out.append(l.rstrip().replace("tcl> ", ""))
        return [l for l in out if l.strip()]

    def write_src(self, v):
        self.src = v
        self.tcl(f"write_source_data -instance_index $inst -value_in_hex -value {v:0{(SRC_W + 3) // 4}X}")

    def read_probe(self):
        out = self.tcl('puts "P=[read_probe_data -instance_index $inst -value_in_hex]"')
        line = next(l for l in out if "P=" in l)
        return int(line.split("P=")[1].strip(), 16)

    def close(self):
        try:
            self.p.stdin.write("end_insystem_source_probe\nexit\n")
            self.p.stdin.flush()
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


def bits(v, lo, n):
    return (v >> lo) & ((1 << n) - 1)


class Probe:
    def __init__(self, v):
        self.raw = v
        self.rdata, self.status, self.devsel_at, self.waits = bits(v, 0, 32), bits(v, 32, 3), bits(v, 35, 4), bits(v, 39, 8)
        self.done_t, self.busy, self.pgood, self.rst_rel, self.ready = (bits(v, k, 1) for k in range(47, 52))
        self.inta, self.req, self.rpar_ok, self.locked, self.perr, self.serr = (bits(v, k, 1) for k in range(52, 58))
        self.build = bits(v, 58, 6)


class Agp:
    def __init__(self, link, ad2_ad4_fixed=False):
        self.l = link
        self.fixed = ad2_ad4_fixed
        self.l.write_src(0)

    def probe(self):
        return Probe(self.l.read_probe())

    def guard(self, what, v):
        if not self.fixed and bits(v, 2, 1) != bits(v, 4, 1):
            raise ValueError(f"{what} 0x{v:08X} drives AD2 and AD4 to different levels, and they are shorted on "
                             "this board. Fix the bridge (A62/A63) and pass --ad2-ad4-fixed.")

    def xfer(self, cmd, addr, wdata=0, be_n=0):
        self.guard("address", addr)
        if cmd & 1:
            self.guard("write data", wdata)
        p = self.probe()
        if not p.ready:
            raise RuntimeError("card not ready: " + describe(p))
        go = bits(self.l.src, 72, 1)
        hold = self.l.src & (1 << 73)
        base = hold | (cmd << 68) | (be_n << 64) | (addr << 32) | wdata
        self.l.write_src(base | (go << 72))          # fields first, toggle second
        self.l.write_src(base | ((go ^ 1) << 72))
        for _ in range(50):
            p = self.probe()
            if p.done_t != go and not p.busy:
                return p
        raise RuntimeError("transaction never completed: " + describe(p))

    def cfg_read(self, reg, func=0):
        # type 0 configuration cycle; on AGP the card's IDSEL is AD16
        return self.xfer(CMD["cfg_read"], (1 << 16) | (func << 8) | (reg & 0xFC))

    def hold_reset(self, on):
        self.l.write_src((self.l.src & ~(1 << 73)) | (int(on) << 73))


def describe(p):
    s = [f"build {p.build}", "PLL locked" if p.locked else "PLL NOT locked",
         "CARD_PGOOD ok" if p.pgood else "CARD_PGOOD low (carrier 12 V off?)",
         "RST# released" if p.rst_rel else "RST# held low", "ready" if p.ready else "not ready yet"]
    if p.inta:
        s.append("INTA# asserted")
    if p.req:
        s.append("REQ# asserted")
    if p.perr or p.serr:
        s.append(f"PERR#={'low' if p.perr else 'high'} SERR#={'low' if p.serr else 'high'}")
    return ", ".join(s)


def show(p, what, fixed):
    if p.status != 0:
        return f"{what}: {STATUS.get(p.status, p.status)} (DEVSEL# at clock {p.devsel_at or '-'})"
    warn = ""
    if not fixed and bits(p.rdata, 2, 1) != bits(p.rdata, 4, 1):
        warn = "  [bits 2/4 differ: the AD2/AD4 short makes this value unreliable]"
    return (f"{what}: 0x{p.rdata:08X}  (DEVSEL# clock {p.devsel_at}, {p.waits} wait, "
            f"parity {'ok' if p.rpar_ok else 'BAD'}){warn}")


def wait_ready(agp, timeout=5.0):
    t = time.time()
    while True:
        p = agp.probe()
        if p.ready or time.time() - t > timeout:
            return p
        time.sleep(0.2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["status", "id", "cfg", "reset"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--ad2-ad4-fixed", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    link = JtagLink(a.verbose)
    try:
        agp = Agp(link, a.ad2_ad4_fixed)
        p = agp.probe()
        print(describe(p))
        if a.cmd == "status":
            return
        if a.cmd == "reset":
            agp.hold_reset(True)
            time.sleep(0.1)
            agp.hold_reset(False)
            print("reset pulsed; " + describe(wait_ready(agp)))
            return
        if not p.ready:
            p = wait_ready(agp)
            if not p.ready:
                sys.exit("card not ready: " + describe(p))
        if a.cmd == "id":
            p = agp.cfg_read(0x00)
            print(show(p, "cfg 0x00", a.ad2_ad4_fixed))
            if p.status == 0:
                ven, dev = p.rdata & 0xFFFF, p.rdata >> 16
                name = NV_DEVICES.get(dev, "unknown device") if ven == 0x10DE else "not NVIDIA"
                print(f"vendor 0x{ven:04X}, device 0x{dev:04X}: {name}")
        elif a.cmd == "cfg":
            regs = [int(x, 0) for x in a.args] or list(range(0, 0x40, 4))
            for r in regs:
                try:
                    print(show(agp.cfg_read(r), f"cfg 0x{r:02X}", a.ad2_ad4_fixed))
                except ValueError as e:
                    print(f"cfg 0x{r:02X}: skipped, {e}")
    finally:
        link.close()


if __name__ == "__main__":
    main()
