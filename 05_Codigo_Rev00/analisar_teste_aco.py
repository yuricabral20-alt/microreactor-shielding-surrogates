#!/usr/bin/env python3
"""Lê os statepoints de teste_aco e resume espectro fino e capturas."""
import glob, os, sys, json
import h5py, numpy as np
import xml.etree.ElementTree as ET
BASE = sys.argv[1]
for pasta in sorted(glob.glob(os.path.join(BASE, "*"))):
    sps = sorted(glob.glob(os.path.join(pasta, "statepoint.*.h5")), key=lambda s: int(s.split(".")[-2]))
    if not sps or not os.path.exists(os.path.join(pasta, "resultado.json")):
        continue
    res = json.load(open(os.path.join(pasta, "resultado.json")))
    raiz = ET.parse(os.path.join(pasta, "tallies.xml")).getroot()
    F = {f.get("id"): f for f in raiz.findall("filter")}
    tal = {t.get("name"): t for t in raiz.findall("tally")}
    f = h5py.File(sps[-1], "r"); T = f["tallies"]
    def get(nome):
        for k in T:
            if k.startswith("tally ") and T[k]["name"][()].decode() == nome:
                n = T[k]["n_realizations"][()]
                s = T[k]["results"][..., 0] / n
                s2 = T[k]["results"][..., 1] / n
                sd = np.sqrt(np.maximum(s2 - s ** 2, 0) / max(n - 1, 1))
                return s, sd
    nome = os.path.basename(pasta)
    d = res["doses"]["P_QF"]
    print(f"\n=== {nome}: D_r {d['det_r']['total_mSv_h']:.3g} (RSD {d['det_r']['rsd']:.2f}; gama {d['det_r']['g_mSv_h']/max(d['det_r']['total_mSv_h'],1e-30):.2f})  D_e {d['det_e']['total_mSv_h']:.3g} (RSD {d['det_e']['rsd']:.2f})")
    # espectro fino
    fid = [i for i in tal["espectro_fino_det_r_g"].find("filters").text.split() if F[i].get("type") == "energy"][0]
    b = np.array(F[fid].find("bins").text.split(), float)
    s, sd = get("espectro_fino_det_r_g"); s = s[:, 0]; sd = sd[:, 0]
    # ponderar pela dose (coeficiente de fótons do tally de dose)
    did = [i for i in tal["dose_det_r_g"].find("filters").text.split() if F[i].get("type") == "energyfunction"][0]
    ef = np.array(F[did].find("energy").text.split(), float); yf = np.array(F[did].find("y").text.split(), float)
    mid = np.sqrt(b[:-1] * b[1:]); h = np.exp(np.interp(np.log(mid), np.log(ef), np.log(yf)))
    dd = s * h; tot = dd.sum()
    if tot > 0:
        sel = (b[:-1] >= 5e6) & (b[1:] <= 10e6 + 1)
        fr = lambda a, c: dd[(mid >= a) & (mid < c)].sum() / tot
        print(f"  dose de fótons por faixa: <3 MeV {fr(0,3e6):.2f} | 3-6 {fr(3e6,6e6):.2f} | 6-7 {fr(6e6,7e6):.2f} | 7.5-7.7 {fr(7.5e6,7.7e6):.2f} | 7.7-9 {fr(7.7e6,9e6):.2f} | >9 {fr(9e6,2e7):.2f}")
        top = np.argsort(dd * sel)[::-1][:4]
        print("  maiores grupos (5-10 MeV):", ", ".join(f"{b[i]/1e6:.1f}-{b[i+1]/1e6:.1f} MeV: {dd[i]/tot:.3f}±{sd[i]*h[i]/tot:.3f}" for i in sorted(top)))
    c, csd = get("capturas_camadas")
    print("  capturas (n,gamma) por nêutron da fonte [camada1, camada2, camada3] x [Fe56, Fe54, H1, total]:")
    for k in range(3):
        print("   ", " ".join(f"{c[k,j]:.3e}" for j in range(4)))
    p, psd = get("perfil_capturas_y")
    p = p.reshape(-1, 2)
    print("  perfil Fe56 (n,gamma) em y, 2 cm (primeiros/últimos 5 bins com valor):", np.array2string(p[:, 0][p[:, 0] > 0][:5], precision=2), "...", np.array2string(p[:, 0][p[:, 0] > 0][-5:], precision=2))
