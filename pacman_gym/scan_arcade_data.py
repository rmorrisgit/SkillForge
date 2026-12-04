"""Report which of pacman.c's embedded arcade data arrays end up in our built binaries.
python -m pacman_gym.scan_arcade_data   (read-only: parses pacman.c, searches the build outputs)"""
import os, re, struct, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "pacman.c", "pacman.c")
BINARIES = [os.path.join(HERE, "pacman_core.dll"), os.path.join(HERE, "web", "pacman_core.wasm")]
ARRAYS = ("rom_tiles", "rom_sprites", "rom_hwcolors", "rom_palette", "rom_wavetable", "snd_dump_prelude", "snd_dump_dead")


def arrays():
    src = open(SRC, encoding="utf-8").read()
    for name in ARRAYS:
        m = re.search(r"static const (uint8_t|uint32_t) " + name + r"\[(\d+)\] = \{(.*?)\};", src, re.S)
        kind, n, body = m.group(1), int(m.group(2)), re.sub(r"//[^\n]*|/\*.*?\*/", "", m.group(3), flags=re.S)
        vals = [int(v, 0) for v in re.findall(r"0[xX][0-9a-fA-F]+|\d+", body)]
        vals += [0] * (n - len(vals))
        data = bytes(vals) if kind == "uint8_t" else struct.pack(f"<{n}I", *vals)
        yield name, kind, n, data


def main():
    bins = {os.path.basename(p): open(p, "rb").read() for p in BINARIES if os.path.exists(p)}
    missing = [p for p in BINARIES if not os.path.exists(p)]
    if missing:
        sys.exit(f"missing build outputs: {missing}")
    total = {b: 0 for b in bins}
    print(f"{'array':18s} {'bytes':>6s}  " + "  ".join(f"{b:>18s}" for b in bins) + "  role")
    for name, kind, n, data in arrays():
        row = []
        for b, blob in bins.items():
            found = data in blob
            total[b] += len(data) if found else 0
            row.append(f"{'PRESENT' if found else 'absent':>18s}")
        role = "sound register dump (reached via snd_tick)" if name.startswith("snd_") else \
               "audio wavetable (snd_frame output only)" if name == "rom_wavetable" else "graphics (gfx_init only)"
        print(f"{name:18s} {len(data):6d}  " + "  ".join(row) + f"  {role}")
    for b, blob in bins.items():
        print(f"{b}: {len(blob)} bytes total, {total[b]} bytes of arcade data arrays present")


if __name__ == "__main__":
    main()
