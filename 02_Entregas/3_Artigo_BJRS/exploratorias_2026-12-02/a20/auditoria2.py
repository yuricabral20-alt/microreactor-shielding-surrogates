import csv, sys, xml.etree.ElementTree as ET
B = sys.argv[1]
conf = B + "/03_OpenMC/trabalho/rev00/confirmacao"; camp = B + "/03_OpenMC/trabalho/rev00/campanha"
doe = {r["id"]: r for r in csv.DictReader(open(B + "/05_Codigo_Rev00/analise_artigo/doe_confirmacoes_d13.csv"))}
c18 = {r["id"]: r for r in csv.DictReader(open(B + "/05_Codigo_Rev00/analise_artigo/confirmacoes_18.csv"))}
NOMEMAT = {"c": "Concreto Portland", "a": "Aco 1008", "p": "Polietileno borado"}

def mats(path):
    r = ET.parse(path).getroot(); out = {}
    for m in r.findall("material"):
        dens = m.find("density")
        nucs = tuple(sorted((n.get("name"), n.get("ao") or n.get("wo")) for n in m.findall("nuclide")))
        sab = tuple(s.get("name") for s in m.findall("sab"))
        out[m.get("id")] = dict(nome=m.get("name"), dens=(dens.get("value"), dens.get("units")), nucs=nucs, sab=sab)
    return out

def geo(path):
    r = ET.parse(path).getroot()
    surf = sorted(((int(x.get("id")), x.get("type"), [float(v) for v in x.get("coeffs").split()], x.get("boundary")) for x in r.findall("surface")))
    cells = {x.get("name"): (x.get("id"), x.get("material")) for x in r.findall("cell")}
    return surf, cells

def tallies(path):
    r = ET.parse(path).getroot()
    filt = {f.get("id"): (f.get("type"), (f.findtext("bins") or "").split()) for f in r.findall("filter")}
    out = []
    for t in r.findall("tally"):
        fids = (t.findtext("filters") or "").split()
        out.append((t.get("name"), [filt[f] for f in fids], (t.findtext("scores") or "").split()))
    return out

def assinatura_tallies(tl, cells):
    # troca ids de célula pelos nomes, para comparar runs com ids diferentes
    id2nome = {v[0]: k for k, v in cells.items()}
    sig = []
    for nome, fl, sc in tl:
        f2 = []
        for typ, bins in fl:
            if typ == "cell": bins = [id2nome.get(b, "??" + b) for b in bins]
            elif typ in ("energy", "energyfunction"): bins = [len(bins), bins[:2], bins[-2:]]
            f2.append((typ, bins))
        sig.append((nome, f2, sc))
    return sig

def descreve(run):
    surf, cells = geo(run + "/geometry.xml"); mm = mats(run + "/materials.xml")
    return surf, cells, mm, tallies(run + "/tallies.xml")

sref, cref, mref, tref = descreve(camp + "/run_020/producao")
sig_ref = assinatura_tallies(tref, cref)
mref_n = {v["nome"]: v for v in mref.values()}
print("Tallies da campanha (run_020):")
for n, fl, sc in sig_ref: print("  ", n, fl, sc)

for i in ("1001", "1002", "1003", "1004", "1005"):
    d = doe[i]; ordem = d["ordem_nome"].split("-")
    run = f"{conf}/run_{i}/producao"
    surf, cells, mm, tl = descreve(run)
    planos = [s for s in surf if s[1] in ("x-plane", "y-plane", "z-plane") and s[3] is None]
    # 4 caixas (contêiner + 3 camadas), cada uma com 6 planos em ordem: -x +x -y +y -z +z
    caixas = [planos[6*k:6*k+6] for k in range(4)]
    X = [c[1][2][0] for c in caixas]; Y = [c[3][2][0] for c in caixas]; Z = [c[5][2][0] for c in caixas]
    erros = []
    if (X[0], Y[0], Z[0]) != (601.5, 117.0, 119.5): erros.append("contêiner")
    for k in range(3):
        m = ordem[k]
        te, tr, tz = X[k+1]-X[k], Y[k+1]-Y[k], Z[k+1]-Z[k]
        if abs(te-float(d[f"t_{m}_e"]))>1e-6 or abs(tr-float(d[f"t_{m}_r"]))>1e-6 or abs(tz-float(d[f"t_{m}_r"]))>1e-6:
            erros.append(f"espessura camada {k+1}")
        cname = [n for n in cells if n.startswith(f"Camada{k+1}_")][0]
        matid = cells[cname][1]
        if not cname.endswith("_" + m) or mm[matid]["nome"] != NOMEMAT[m]: erros.append(f"material camada {k+1}")
    for det in ("Detector_radial", "Detector_axial", "Ar_conteiner", "Ar_externo"):
        if mm[cells[det][1]]["nome"] != "Air": erros.append("material " + det)
    esferas = [s[2] for s in surf if s[1] == "sphere" and s[3] is None]
    if esferas != [[195.0, 417.0, -19.5, 22.9], [901.5, 0.0, -19.5, 22.9]]: erros.append("detectores")
    # célula do detector usa a esfera certa
    mat_iguais = all(mm_[k2] == mref_n[mm_["nome"]][k2] for mm_ in mm.values() for k2 in ("dens", "nucs", "sab"))
    tal_iguais = assinatura_tallies(tl, cells) == sig_ref
    c = c18[i]
    mesmo = all(abs(float(c[f"t_{m}_{x}"]) - float(d[f"t_{m}_{x}"])) < 1e-9 for m in "cap" for x in "re")
    print(f"{i} {d['ordem_nome']} | geometria e ordem: {'OK' if not erros else erros} | materiais = campanha: {mat_iguais} | tallies = campanha (por nome de célula): {tal_iguais} | projeto = previsão do GP: {mesmo}")
