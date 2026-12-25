"""Independent PUSCH DM-RS grids from Sionna (PUSCHConfig.dmrs_grid):
    python3 ofdm/tools/gen_grid_vectors.py > ofdm/test/vectors/dmrs_sionna.txt
Per case: a header line
  type n_cdm length n_prb n_id n_scid slot dmrs_symbol_mask beta n_ports ports...
then one line per port: for every DM-RS symbol (in order) 12*n_prb chars,
'.' = 0, else 'a'..'d' = sign pattern of (re, im): a ++, b +-, c -+, d --."""
import numpy as np
from sionna.phy.nr import PUSCHConfig, CarrierConfig

rng = np.random.default_rng(6411)
cases = []
for config_type in (1, 2):
    for length in (1, 2):
        for n_cdm in ((1, 2) if config_type == 1 else (1, 2, 3)):
            for addpos in (0, 1, 3):
                if length == 2 and addpos > 1:
                    continue
                cases.append((config_type, length, n_cdm, addpos))
for config_type, length, n_cdm, addpos in cases:
    c = PUSCHConfig()
    c.carrier.n_size_grid = 24
    c.carrier.slot_number = int(rng.integers(0, 10))
    c.n_size_bwp = int(rng.integers(1, 25))
    c.dmrs.config_type = config_type
    c.dmrs.length = length
    c.dmrs.additional_position = addpos
    c.dmrs.num_cdm_groups_without_data = n_cdm
    nid = int(rng.integers(0, 65536))
    c.dmrs.n_id = (nid, nid)
    c.dmrs.n_scid = int(rng.integers(0, 2))
    nports = (4 if config_type == 1 else 6) * length
    usable = [p for p in range(nports) if ((p // 2) % (2 if config_type == 1 else 3)) < n_cdm]
    sel = sorted(rng.choice(usable, size=min(4, len(usable)), replace=False).tolist())
    c.num_layers = len(sel)
    c.num_antenna_ports = len(sel)
    c.dmrs.dmrs_port_set = sel
    try:
        g = c.dmrs_grid
    except Exception as e:  # noqa: BLE001  configuration Sionna rejects
        import sys
        print("skip", config_type, length, n_cdm, addpos, e, file=sys.stderr)
        continue
    syms = list(c.dmrs_symbol_indices)
    mask = sum(1 << l for l in syms)
    beta = float(c.dmrs.beta)
    print(config_type, n_cdm, length, c.num_resource_blocks, nid, c.dmrs.n_scid,
          c.carrier.slot_number, mask, "%.9f" % beta, len(sel), *sel)
    for j in range(len(sel)):
        s = []
        for l in syms:
            for k in range(g.shape[1]):
                v = g[j, k, l]
                if abs(v) < 1e-9:
                    s.append('.')
                else:
                    s.append('abcd'[(v.real < 0) * 2 + (v.imag < 0)])
        print("".join(s))
