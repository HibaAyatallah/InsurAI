"""Build a read-only, human-review package for Car Damage annotations.

Reads data/raw/car_damage and writes only under data/processed/car_damage_review.
It never edits source images or annotations and never guesses replacement points.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "car_damage"
OUT = ROOT / "data" / "processed" / "car_damage_review"
SPLITS = (
    ("train", "0Train_via_annos.json", Path("image") / "image"),
    ("validation", "0Val_via_annos.json", Path("validation") / "validation"),
)
COLORS = ["#ef4444", "#2563eb", "#16a34a", "#eab308", "#a855f7", "#06b6d4", "#f97316"]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_overlay(source: Path, record: dict[str, Any], out: Path, *, thumbnail: tuple[int, int] | None = None) -> None:
    with Image.open(source) as original:
        image = original.convert("RGB")
    draw = ImageDraw.Draw(image, "RGBA")
    for index, region in enumerate(record.get("regions", [])):
        xs, ys = region.get("all_x", []), region.get("all_y", [])
        if len(xs) != len(ys) or len(xs) < 3:
            continue
        points = [(float(x), float(y)) for x, y in zip(xs, ys)]
        color = COLORS[index % len(COLORS)]
        rgba = tuple(bytes.fromhex(color.lstrip("#"))) + (65,)
        draw.polygon(points, fill=rgba, outline=color, width=max(2, image.width // 500))
        x, y = points[0]
        draw.text((max(0, x), max(0, y)), str(region.get("class", "?")), fill="white", stroke_width=2, stroke_fill="black")
    if thumbnail:
        image.thumbnail(thumbnail)
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out, quality=88)


def main() -> int:
    if not RAW.is_dir():
        raise SystemExit(f"Dataset absent: {RAW}")
    OUT.mkdir(parents=True, exist_ok=True)
    visual_dir = OUT / "visualizations"
    visual_dir.mkdir(exist_ok=True)

    annotations: dict[str, dict[str, Any]] = {}
    image_paths: dict[str, Path] = {}
    image_sizes: dict[str, tuple[int, int]] = {}
    hash_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    image_hashes: dict[str, str] = {}
    for split, json_name, image_dir in SPLITS:
        records = read_json(RAW / json_name)
        for name, record in records.items():
            rel = (image_dir / name).as_posix()
            key = f"{split}:{name}"
            path = RAW / image_dir / name
            annotations[key] = record
            image_paths[key] = path
            with Image.open(path) as im:
                image_sizes[key] = im.size
            digest = sha256(path)
            image_hashes[key] = digest
            hash_groups[digest].append({"split": split, "filename": name, "path": rel})

    anomalies: list[dict[str, Any]] = []
    class_counts: Counter[str] = Counter()
    split_totals: Counter[str] = Counter()
    for key, record in annotations.items():
        split, filename = key.split(":", 1)
        width, height = image_sizes[key]
        for region_index, region in enumerate(record.get("regions", [])):
            xs = [float(v) for v in region["all_x"]]
            ys = [float(v) for v in region["all_y"]]
            label = str(region.get("class", ""))
            class_counts[label] += 1
            # Preserve the project's established validator convention: strict
            # outside means x<0/y<0/x>width/y>height. The >10 metric is measured
            # from the last valid pixel center (width-1, height-1).
            strict = min(xs) < 0 or min(ys) < 0 or max(xs) > width or max(ys) > height
            overrun = max(0.0, -min(xs), -min(ys), max(xs) - (width - 1), max(ys) - (height - 1))
            if not strict:
                continue
            entirely_outside = max(xs) < 0 or min(xs) > width or max(ys) < 0 or min(ys) > height
            severity = "over_10px" if overrun > 10 else "other_out_of_bounds"
            status = "invalide" if entirely_outside else "incertaine"
            anomalies.append({
                "id": f"{split}:{filename}#{region_index}", "split": split,
                "filename": filename, "path": (Path("../../raw/car_damage") / (Path("image/image") if split == "train" else Path("validation/validation")) / filename).as_posix(),
                "region_index": region_index, "class": label, "image_width": width, "image_height": height,
                "bbox_xyxy": [min(xs), min(ys), max(xs), max(ys)], "point_count": len(xs),
                "all_x": xs, "all_y": ys,
                "overrun_from_last_pixel_center_px": round(overrun, 3), "severity": severity,
                "entire_bbox_outside": entirely_outside, "classification": status,
                "review_status": "à confirmer visuellement", "correction": None,
                "rationale": ("Polygone entièrement hors image; invalide comme masque visible, à vérifier avec la source." if entirely_outside
                              else "Coordonnées hors limites; géométrie et intention de l'annotateur à vérifier. Aucune coordonnée proposée."),
                "annotation_source": "0Train_via_annos.json" if split == "train" else "0Val_via_annos.json",
            })
            split_totals[f"{split}_anomalies"] += 1
    anomalies.sort(key=lambda a: (a["severity"] != "over_10px", -a["overrun_from_last_pixel_center_px"], a["split"], a["filename"], a["region_index"]))

    duplicate_groups = []
    for digest, members in sorted(hash_groups.items()):
        if len(members) < 2:
            continue
        if not {m["split"] for m in members} >= {"train", "validation"}:
            continue
        member_data = []
        for member in members:
            key = f"{member['split']}:{member['filename']}"
            regions = annotations[key].get("regions", [])
            hist = dict(sorted(Counter(str(r.get("class", "")) for r in regions).items()))
            signature = [[r.get("class"), r.get("all_x"), r.get("all_y")] for r in regions]
            sig = hashlib.sha256(json.dumps(signature, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            preview_name = f"duplicate_{digest[:12]}_{member['split']}.jpg"
            preview_path = visual_dir / preview_name
            if not preview_path.exists():
                make_overlay(image_paths[key], annotations[key], preview_path, thumbnail=(900, 650))
            member_data.append({**member, "region_count": len(regions), "class_counts": hist,
                                "annotation_signature_sha256": sig,
                                "preview": f"visualizations/{preview_name}"})
        duplicate_groups.append({"sha256": digest, "members": member_data, "annotation_conflict": len({m["annotation_signature_sha256"] for m in member_data}) > 1,
                                 "proposed_decision": "Garder la copie train comme référence provisoire; déplacer la copie validation dans train uniquement après arbitrage manuel des masques.",
                                 "decision_status": "proposition à valider", "reason": "Même contenu image dans deux splits; annotations non identiques."})

    # The manifest covers every source image. Cross-split exact copies are
    # provisionally assigned to train together; all other entries retain splits.
    cross_members = {(m["split"], m["filename"]) for group in duplicate_groups for m in group["members"]}
    manifest_entries = []
    for key, path in sorted(image_paths.items()):
        split, filename = key.split(":", 1)
        proposed = "train" if (split, filename) in cross_members else split
        group = next((g["sha256"] for g in duplicate_groups if any(m["split"] == split and m["filename"] == filename for m in g["members"])), None)
        manifest_entries.append({"path": path.relative_to(RAW).as_posix(), "current_split": split, "proposed_split": proposed,
                                 "sha256": group or image_hashes[key], "review_required": group is not None,
                                 "status": "proposition non appliquée" if group else "conserver le split actuel"})

    # Contact sheets for the 131 high-overrun regions, keeping each region
    # individually represented, even when several belong to one image.
    high = [a for a in anomalies if a["severity"] == "over_10px"]
    font = ImageFont.load_default()
    for page_start in range(0, len(high), 12):
        page_items = high[page_start:page_start + 12]
        sheet = Image.new("RGB", (1200, 720), "#eef3f8")
        draw = ImageDraw.Draw(sheet)
        for offset, item in enumerate(page_items):
            col, row = offset % 4, offset // 4
            x, y = col * 300, row * 240
            key = f"{item['split']}:{item['filename']}"
            thumb_path = visual_dir / f"thumb_{item['split']}_{item['filename']}.jpg"
            if not thumb_path.exists():
                make_overlay(image_paths[key], annotations[key], thumb_path, thumbnail=(286, 190))
            with Image.open(thumb_path) as im:
                thumb = im.convert("RGB")
            sheet.paste(thumb, (x + (286 - thumb.width) // 2, y))
            label = f"{item['split']} · {item['filename'][:24]} · r{item['region_index']} · +{item['overrun_from_last_pixel_center_px']:.1f}px"
            draw.text((x + 4, y + 193), label, fill="#102a43", font=font)
            draw.text((x + 4, y + 208), f"classe={item['class']} | bbox={item['bbox_xyxy']}", fill="#334e68", font=font)
        out = visual_dir / f"over_10px_contact_{page_start // 12 + 1:02d}.jpg"
        sheet.save(out, quality=88)

    report = build_report(anomalies, duplicate_groups, class_counts, split_totals, len(annotations))
    (OUT / "review_report.md").write_text(report, encoding="utf-8")
    correction_doc = {
        "schema_version": 1, "dataset": "Car Damage", "created_on": date.today().isoformat(),
        "source_is_read_only": True, "corrections_applied": False,
        "policy": "Aucune coordonnée n'est inférée ni écrêtée. Les décisions ci-dessous sont provisoires; une correction requiert une validation humaine explicite et une valeur source vérifiable.",
        "class_names": sorted(class_counts), "reviewed_regions": anomalies,
    }
    (OUT / "annotation_corrections.json").write_text(json.dumps(correction_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    split_doc = {
        "schema_version": 1, "created_on": date.today().isoformat(), "dataset": "Car Damage",
        "status": "proposition non appliquée; validation humaine requise",
        "policy": "Groupes d'images identiques indivisibles. Proposition conservatrice: garder l'exemplaire train comme référence et déplacer la copie validation vers train après arbitrage des annotations. Le manifeste ne déplace aucun fichier.",
        "cross_split_duplicate_groups": duplicate_groups, "images": manifest_entries,
    }
    (OUT / "split_manifest.json").write_text(json.dumps(split_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "review_data.json").write_text(json.dumps({"anomalies": anomalies, "duplicate_groups": duplicate_groups}, ensure_ascii=False), encoding="utf-8")
    html = build_html()
    html = html.replace("fetch('review_data.json').then(r=>r.json()).then(data=>{", "const data=__REVIEW_DATA__;{")
    html = html.replace("$('duplicates').append(sec)});});", "$('duplicates').append(sec)});}")
    html = html.replace("__REVIEW_DATA__", json.dumps({"anomalies": anomalies, "duplicate_groups": duplicate_groups}, ensure_ascii=False).replace("</", "<\\/"))
    (OUT / "index.html").write_text(html, encoding="utf-8")
    special = next((a for a in anomalies if a["filename"] == "06012020_095245image469079.jpg"), None)
    if special:
        key = f"{special['split']}:{special['filename']}"
        make_overlay(image_paths[key], annotations[key], visual_dir / "06012020_095245image469079_overlay.jpg")
    print(f"review workspace={OUT}")
    print(f"anomalies={len(anomalies)} over_10px={len(high)} other_out_of_bounds={len(anomalies)-len(high)} duplicates_cross_split={len(duplicate_groups)}")
    print(f"classes={json.dumps(dict(sorted(class_counts.items())), ensure_ascii=False)}")
    return 0


def build_report(anomalies: list[dict[str, Any]], groups: list[dict[str, Any]], classes: Counter[str], splits: Counter[str], image_count: int) -> str:
    high = [a for a in anomalies if a["severity"] == "over_10px"]
    invisible = [a for a in anomalies if a["entire_bbox_outside"]]
    lines = [
        "# Revue contrôlée des annotations Car Damage", "",
        f"Généré le {date.today().isoformat()} par `scripts/build_car_damage_review.py`. Les sources sous `data/raw/` sont en lecture seule.", "",
        "> Aucun polygone n'a été corrigé, écrêté ou supprimé. Les catégories préremplies sont des décisions provisoires fondées sur la géométrie; l'interface permet la revue humaine. Les coordonnées de remplacement restent absentes.", "",
        "## Périmètre et structure", "",
        f"- {image_count:,} images annotées; {sum(classes.values()):,} régions; {len(classes)} classes sources.",
        "- Chaque enregistrement JSON contient `name` et `regions`; chaque région utilise `all_x`, `all_y`, `class`.",
        "- Les nombres de points x/y correspondent; les polygones sont conservés dans la structure d'origine.", "",
        "## Anomalies géométriques", "",
        f"- {len(anomalies):,} régions hors limites selon le validateur (x<0, y<0, x>largeur, y>hauteur).",
        f"- {len(high)} régions dépassent de plus de 10 px depuis le dernier centre de pixel valide; elles sont toutes présentées dans les planches `visualizations/over_10px_contact_*.jpg` et individuellement dans l'interface.",
        f"- {len(anomalies)-len(high):,} autres régions hors limites sont navigables dans l'interface.",
        f"- {len(invisible)} boîte(s) entièrement hors image.",
        "- Catégorisation initiale: les polygones entièrement hors image sont marqués `invalide` comme masques visibles; les autres sont `incertaine` jusqu'à l'examen de la scène et de l'annotation. Rien n'est présumé `correct` ou à corriger sans décision humaine.", "",
        "### Anomalie prioritaire", "",
        "`image/image/06012020_095245image469079.jpg`, région 0 (`rach`): image 1632×1224, boîte [2142, 284, 2860, 1077], donc entièrement hors champ. Le polygone ne permet pas de récupérer une forme correcte. Décision provisoire: invalide comme masque visible; vérifier l'image source et le processus d'annotation. La région 1 reste séparée et n'est pas modifiée.", "",
        "## Doublons exacts entre train et validation", "",
        f"{len(groups)} groupes identifiés par SHA-256. Pour chaque groupe, l'interface et `split_manifest.json` donnent les chemins, les comptes par classe, le nombre de régions et l'empreinte de l'annotation.",
        "Tous les groupes ont une empreinte de polygones différente entre copies; les différences de comptes par classe/région sont particulièrement visibles pour certains. La décision proposée est de conserver l'image train et d'affecter sa copie validation au split train, après arbitrage manuel des masques. Aucune copie n'est déplacée/supprimée.", "",
        "### Décisions proposées par groupe", "",
        "| SHA-256 (préfixe) | Copie(s) / split | Conflit annotations | Décision proposée |", "|---|---|---:|---|",
    ]
    for group in groups:
        members = "; ".join(f"`{m['path']}` ({m['region_count']} rég., {m['class_counts']})" for m in group["members"])
        lines.append(f"| `{group['sha256'][:12]}` | {members} | {'oui' if group['annotation_conflict'] else 'non'} | Garder train, arbitrer les masques, regrouper en train |")
    lines += ["", "## Classes", "", "| Classe source (non traduite) | Régions |", "|---|---:|"]
    lines += [f"| `{name}` | {count:,} |" for name, count in sorted(classes.items())]
    lines += ["", "## Interface de revue", "", "Ouvrir `index.html` dans un navigateur (fichier autonome; le navigateur peut demander l'autorisation d'afficher les images du dossier source). Filtrer par split, gravité, classe et statut; naviguer région par région; comparer l'image brute au polygone superposé; enregistrer une décision locale et télécharger un export JSON. Les choix du navigateur sont des propositions et ne modifient ni les annotations ni les manifests présents.", "", "## Manifeste de séparation", "", "`split_manifest.json` couvre les images et garde chaque groupe exact dans un split. La proposition déplace logiquement les cinq copies validation vers train (sans opération fichier). Les groupes de doublons exacts internes à un split restent dans leur split. Cette option réduit la validation de cinq copies et ne constitue pas une stratégie définitive d'évaluation; la taille des groupes et la provenance métier doivent être revues avant toute publication.", "", "## Suite proposée", "", "1. Valider/corriger chaque région en s'appuyant sur une annotation source fiable; garder `review_status` et le motif.", "2. Arbitrer les cinq conflits de masques avant de générer les corrections.", "3. Valider la proposition de split, puis exporter seulement vers `data/processed/`.", "4. Relancer le validateur et vérifier les empreintes avant toute conversion YOLO.", "5. Ne lancer aucun entraînement avant validation humaine complète.", ""]
    return "\n".join(lines)


def build_html() -> str:
    return r'''<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>InsurAI · Revue Car Damage</title><style>
:root{font-family:Inter,system-ui,Segoe UI,sans-serif;color:#102a43;background:#f2f6fb}body{margin:0}.top{background:#102d50;color:white;padding:22px 28px;display:flex;justify-content:space-between;align-items:center}.top h1{font-size:20px;margin:0}.top small{color:#bed7f2}.wrap{max-width:1400px;margin:22px auto;padding:0 18px}.notice{background:#fff7df;border:1px solid #f0d17b;padding:12px 16px;border-radius:10px;margin-bottom:16px}.filters,.card,.dups{background:white;border:1px solid #d9e3ef;border-radius:12px;padding:16px;margin-bottom:16px}.filters{display:flex;gap:10px;flex-wrap:wrap}select,input,button{border:1px solid #c8d5e3;border-radius:8px;background:white;padding:9px;color:#102a43}button{cursor:pointer;background:#e6f2ff;border-color:#a9c9ea;font-weight:600}button.primary{background:#155da8;color:white}.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}.visual{position:relative;background:#e8eef5;display:flex;align-items:center;justify-content:center;min-height:300px;max-height:62vh;overflow:auto;border-radius:8px}.visual img{max-width:100%;max-height:62vh;object-fit:contain}.visual svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}.visual svg polygon{fill:#ef44444d;stroke:#ef4444;stroke-width:3;vector-effect:non-scaling-stroke}.meta{font-size:13px;line-height:1.6;color:#486581}.meta strong{color:#102a43}.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.decision{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}.decision button.active{outline:3px solid #3b82f6}.dupgrid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.member{background:#f5f8fb;padding:12px;border-radius:8px;overflow-wrap:anywhere}.hidden{display:none}.help{font-size:12px;color:#627d98}.counter{font-weight:700;color:#155da8}@media(max-width:800px){.grid,.dupgrid{grid-template-columns:1fr}.top{padding:16px;align-items:flex-start;gap:10px;flex-direction:column}.visual{min-height:220px}}
</style></head><body><header class="top"><div><h1>InsurAI · Revue contrôlée Car Damage</h1><small>Outil local de consultation et de décisions humaines</small></div><div class="row"><a href="review_report.md" style="color:white">Rapport</a><button id="export">Télécharger les décisions JSON</button></div></header><main class="wrap"><div class="notice"><strong>Sources protégées :</strong> aucune modification des images ou annotations brutes. Les décisions sont sauvegardées dans le navigateur et exportables. Aucun écrêtage ni coordonnées inventées.</div><section class="filters"><select id="severity"><option value="">Toutes gravités</option><option value="over_10px">Dépassement &gt; 10 px</option><option value="other_out_of_bounds">Autres hors limites</option></select><select id="split"><option value="">Tous splits</option><option>train</option><option>validation</option></select><select id="klass"><option value="">Toutes classes</option></select><select id="status"><option value="">Tous statuts</option><option>incertaine</option><option>invalide</option><option>correcte</option><option>à corriger</option></select><input id="search" placeholder="Nom de fichier / classe"><span class="counter" id="counter"></span></section><section class="card"><div class="row"><button id="prev">← Précédente</button><button id="next">Suivante →</button><span id="position"></span></div><h2 id="title"></h2><div class="grid"><div><div class="visual"><img id="original"></div><div class="help">Image originale, sans retouche.</div></div><div><div class="visual"><img id="overlay"><svg id="svg" preserveAspectRatio="none"><polygon id="polygon"></polygon></svg></div><div class="help">Même image avec le polygone sélectionné (rouge). Les portions hors champ sont coupées seulement à l’affichage.</div></div></div><p class="meta" id="details"></p><div class="decision" id="choices"></div><label>Motif / observation <input id="note" style="width:min(620px,90%)" placeholder="Décrire l'observation, sans deviner de coordonnées"></label><div class="row"><button class="primary" id="save">Enregistrer la décision locale</button><span class="help" id="saved"></span></div></section><section class="dups"><h2>5 groupes de doublons train / validation</h2><div id="duplicates"></div></section></main><script>
fetch('review_data.json').then(r=>r.json()).then(data=>{const A=data.anomalies,D=data.duplicate_groups, choices=['correcte','à corriger','incertaine','invalide'];let filtered=[],idx=0, decisions={};try{decisions=JSON.parse(localStorage.getItem('insurai-review-decisions')||'{}')}catch(e){decisions={}};const $=id=>document.getElementById(id);[...new Set(A.map(x=>x.class))].sort().forEach(c=>{let o=document.createElement('option');o.textContent=c;$('klass').append(o)});function getFiltered(){let s=$('severity').value,sp=$('split').value,k=$('klass').value,st=$('status').value,q=$('search').value.toLowerCase();return A.filter(a=>(!s||a.severity===s)&&(!sp||a.split===sp)&&(!k||a.class===k)&&(!st||(decisions[a.id]?.classification||a.classification)===st)&&(!q||`${a.filename} ${a.class} ${a.id}`.toLowerCase().includes(q)))}function render(){filtered=getFiltered();idx=Math.min(idx,Math.max(0,filtered.length-1));$('counter').textContent=`${filtered.length} anomalies visibles`;let a=filtered[idx];if(!a){$('title').textContent='Aucun résultat';return}$('position').textContent=`${idx+1} / ${filtered.length}`;$('title').textContent=`${a.split} · ${a.filename} · région ${a.region_index}`;let src=a.path;$('original').src=src;$('overlay').src=src;$('polygon').setAttribute('points',a.all_x.map((x,i)=>`${x},${a.all_y[i]}`).join(' '));$('svg').setAttribute('viewBox',`0 0 ${a.image_width} ${a.image_height}`);const im=$('overlay'),svg=$('svg');function align(){const r=im.getBoundingClientRect(),c=im.parentElement.getBoundingClientRect();svg.style.inset='auto';svg.style.left=(r.left-c.left)+'px';svg.style.top=(r.top-c.top)+'px';svg.style.width=r.width+'px';svg.style.height=r.height+'px'}im.onload=align;requestAnimationFrame(align);$('details').innerHTML=`<strong>Classe :</strong> ${a.class} · <strong>Image :</strong> ${a.image_width}×${a.image_height} · <strong>Points :</strong> ${a.point_count}<br><strong>Bbox :</strong> [${a.bbox_xyxy.join(', ')}] · <strong>Dépassement :</strong> ${a.overrun_from_last_pixel_center_px} px · <strong>Entièrement hors image :</strong> ${a.entire_bbox_outside?'oui':'non'}<br><strong>Statut initial :</strong> ${a.classification} · ${a.rationale}<br><strong>Source :</strong> ${a.annotation_source}, région ${a.region_index}`;let current=decisions[a.id]||{classification:a.classification,note:''};$('note').value=current.note||'';$('choices').innerHTML='';choices.forEach(c=>{let b=document.createElement('button');b.textContent=c;b.className=current.classification===c?'active':'';b.onclick=()=>{current.classification=c;decisions[a.id]=current;localStorage.setItem('insurai-review-decisions',JSON.stringify(decisions));render()};$('choices').append(b)});$('save').onclick=()=>{current.note=$('note').value;decisions[a.id]=current;localStorage.setItem('insurai-review-decisions',JSON.stringify(decisions));$('saved').textContent='Décision conservée dans ce navigateur (non appliquée aux fichiers).';render()}}['severity','split','klass','status','search'].forEach(id=>$(id).addEventListener('input',()=>{idx=0;render()}));$('prev').onclick=()=>{idx=Math.max(0,idx-1);render()};$('next').onclick=()=>{idx=Math.min(filtered.length-1,idx+1);render()};$('export').onclick=()=>{let blob=new Blob([JSON.stringify({status:'propositions non appliquées',decisions},null,2)],{type:'application/json'}),a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='human_review_decisions.json';a.click();URL.revokeObjectURL(a.href)};D.forEach((g,n)=>{let sec=document.createElement('article');sec.className='card';sec.innerHTML=`<h3>Groupe ${n+1} · SHA-256 ${g.sha256.slice(0,16)}… · conflit ${g.annotation_conflict?'oui':'non'}</h3><p>${g.proposed_decision}</p><div class="dupgrid">${g.members.map(m=>`<div class="member"><strong>${m.split}</strong><br>${m.path}<br>Régions: ${m.region_count}<br>Classes: ${JSON.stringify(m.class_counts)}<br>Empreinte annotations: <code>${m.annotation_signature_sha256.slice(0,18)}…</code><br><img src="${m.preview}" style="max-width:100%;max-height:230px;margin-top:8px"></div>`).join('')}</div>`;$('duplicates').append(sec)});});
</script></body></html>'''


if __name__ == "__main__":
    main()
