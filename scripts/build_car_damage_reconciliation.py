"""Build a manual reconciliation interface for duplicate masks and OOB regions.

Only reads data/raw and writes review artifacts below data/processed.
No mask is selected, merged, clipped, or deleted by this tool.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "car_damage"
OUT = ROOT / "data" / "processed" / "car_damage_review"
COLORS = ["#ef4444", "#2563eb", "#16a34a", "#eab308", "#a855f7", "#06b6d4", "#f97316", "#ec4899"]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(region: dict[str, Any]) -> str:
    val = {"class": region.get("class"), "all_x": region.get("all_x"), "all_y": region.get("all_y")}
    return hashlib.sha256(json.dumps(val, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def mask_iou(a: dict[str, Any], b: dict[str, Any], width: int, height: int) -> float:
    # Rasterized IoU is a review hint only. Resolution is capped for speed;
    # points are never changed in any output annotation.
    scale = min(1.0, 512 / max(width, height))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    masks = []
    for region in (a, b):
        mask = Image.new("1", size, 0)
        draw = ImageDraw.Draw(mask)
        points = [(round(float(x) * scale), round(float(y) * scale)) for x, y in zip(region["all_x"], region["all_y"])]
        if len(points) >= 3:
            draw.polygon(points, fill=1)
        masks.append(mask)
    intersection = ImageChops.logical_and(masks[0], masks[1]).histogram()[255]
    # Pillow mode "1" stores foreground in histogram bin 1, whereas the
    # logical_and result stores its foreground in bin 255.
    area_a, area_b = (mask.histogram()[1] for mask in masks)
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def save_group_visual(group: dict[str, Any], output: Path) -> None:
    """Save side-by-side source-image previews with each version's masks."""
    panel_w, panel_h, header = 680, 470, 42
    canvas = Image.new("RGB", (panel_w * len(group["members"]), panel_h + header), "white")
    draw_canvas = ImageDraw.Draw(canvas)
    member_colors = ["#e63946", "#2563eb", "#16a34a", "#a855f7"]
    for mi, member in enumerate(group["members"]):
        image_path = RAW / member["path"]
        with Image.open(image_path) as source:
            image = source.convert("RGBA")
        scale = min(panel_w / image.width, panel_h / image.height)
        new_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        image = image.resize(new_size)
        x0 = mi * panel_w + (panel_w - new_size[0]) // 2
        y0 = header + (panel_h - new_size[1]) // 2
        overlay = Image.new("RGBA", new_size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        color = member_colors[mi % len(member_colors)]
        rgb = tuple(bytes.fromhex(color[1:]))
        rec = member["original_annotation"]
        for ri, region in enumerate(rec["regions"]):
            pts = [(round(float(x) * scale), round(float(y) * scale)) for x, y in zip(region["all_x"], region["all_y"])]
            if len(pts) >= 3:
                draw.polygon(pts, fill=rgb + (58,), outline=rgb + (245,), width=2)
                tx, ty = pts[0]
                draw.text((max(0, tx), max(0, ty)), f"r{ri} {region['class']}", fill="white", stroke_width=2, stroke_fill="black")
        image.alpha_composite(overlay)
        canvas.paste(image.convert("RGB"), (x0, y0))
        draw_canvas.text((mi * panel_w + 8, 13), f"{member['split']} · {member['path']}", fill="#102a43")
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=90)


def main() -> None:
    manifest = read_json(OUT / "split_manifest.json")
    correction_doc = read_json(OUT / "annotation_corrections.json")
    train = read_json(RAW / "0Train_via_annos.json")
    val = read_json(RAW / "0Val_via_annos.json")
    raw_by_split = {"train": train, "validation": val}
    groups_out = []
    comparison_groups = []
    for group in manifest["duplicate_groups"]:
        members = []
        for member in group["members"]:
            filename = Path(member["path"]).name
            rec = raw_by_split[member["current_split"]][filename]
            width = height = None
            image_path = RAW / member["path"]
            with Image.open(image_path) as im:
                width, height = im.size
            regions = []
            counts = Counter()
            for ri, region in enumerate(rec["regions"]):
                xs, ys = [float(x) for x in region["all_x"]], [float(y) for y in region["all_y"]]
                counts[region["class"]] += 1
                regions.append({"id": f"{group['sha256'][:12]}:{member['current_split']}:{filename}#{ri}",
                                "region_index": ri, "class": region["class"], "all_x": xs, "all_y": ys,
                                "vertex_count": len(xs), "bbox_xyxy": [min(xs), min(ys), max(xs), max(ys)],
                                "fingerprint": fingerprint(region), "original_annotation": region})
            members.append({"split": member["current_split"], "path": member["path"], "filename": filename,
                            "width": width, "height": height, "class_counts": dict(sorted(counts.items())),
                            "region_count": len(regions), "regions": regions,
                            "original_annotation": rec})
        pairs = []
        for ia, left in enumerate(members):
            for right in members[ia + 1:]:
                for lr in left["regions"]:
                    for rr in right["regions"]:
                        iou = mask_iou(lr, rr, left["width"], left["height"])
                        exact = lr["fingerprint"] == rr["fingerprint"]
                        pairs.append({"left_region_id": lr["id"], "left_region_index": lr["region_index"],
                                      "left_class": lr["class"], "right_region_id": rr["id"],
                                      "right_region_index": rr["region_index"], "right_class": rr["class"],
                                      "rasterized_mask_iou": round(iou, 5), "exact_annotation_match": exact,
                                      "geometric_candidate_only": iou >= 0.10 and not exact,
                                      "class_agreement": lr["class"] == rr["class"]})
        pairs.sort(key=lambda p: (-p["rasterized_mask_iou"], p["left_region_index"], p["right_region_index"]))
        group_out = {"group_id": group["sha256"], "sha256": group["sha256"],
                     "cross_split": group["cross_split"], "members": members,
                     "polygon_pair_comparisons": pairs,
                     "possible_additional_regions": {
                         region["id"]: ("no_overlap_candidate_at_iou_0.10" if not any(
                             (p["left_region_id"] == region["id"] or p["right_region_id"] == region["id"])
                             and p["rasterized_mask_iou"] >= 0.10 for p in pairs) else "overlap_candidate_exists")
                         for member in members for region in member["regions"]},
                     "automated_decision": None,
                     "warning": "Les correspondances IoU sont des pistes géométriques et ne valident ni l'identité du dommage ni la classe."}
        groups_out.append(group_out)
        if group["cross_split"]:
            comparison_groups.append({"group_id": group["sha256"], "sha256": group["sha256"],
                                      "members": [{"split": m["split"], "path": m["path"], "class_counts": m["class_counts"],
                                                   "region_count": m["region_count"], "regions": [
                                                       {"region_index": r["region_index"], "class": r["class"],
                                                        "vertex_count": r["vertex_count"], "bbox_xyxy": r["bbox_xyxy"],
                                                        "polygon_fingerprint_sha256": r["fingerprint"]} for r in m["regions"]]}
                                                  for m in members],
                                      "polygon_pair_comparisons": pairs,
                                      "decision_status": "pending_manual_arbitration"})

    anomalies = correction_doc["reviewed_regions"]
    data = {"generated_on": date.today().isoformat(), "duplicate_groups": groups_out,
            "anomalies": anomalies,
            "classes": correction_doc.get("class_names", sorted({r["class"] for g in groups_out for m in g["members"] for r in m["regions"]})),
            "policy": "Comparaisons géométriques indicatives; aucune sélection, fusion, exclusion ou correction automatique."}
    for group in groups_out:
        save_group_visual(group, OUT / "visualizations" / f"duplicate_compare_{group['group_id'][:12]}.jpg")
    (OUT / "reconciliation_data.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    comparison = {"schema_version": 2, "created_on": date.today().isoformat(),
                  "method": "Image equality by byte SHA-256. Annotation equality requires identical class and all_x/all_y. Polygon IoU is rasterized at max side 512 px as a candidate clue only; it does not assert same damage.",
                  "cross_split_group_count": len(comparison_groups), "groups": comparison_groups}
    (OUT / "duplicate_annotation_comparison.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "reconciliation.html").write_text(build_html(data), encoding="utf-8")
    export_stub = {"schema_version": 1, "dataset": "Car Damage", "created_on": date.today().isoformat(),
                   "status": "decisions manuelles non validées", "decisions": []}
    (OUT / "reconciliation_decisions.json").write_text(json.dumps(export_stub, ensure_ascii=False, indent=2), encoding="utf-8")
    report = (OUT / "review_report.md").read_text(encoding="utf-8")
    marker = "\n## Réconciliation détaillée des doublons"
    if marker in report:
        report = report.split(marker, 1)[0]
    report += (f"\n## Réconciliation détaillée des doublons\n\n"
               f"- {len(groups_out)} groupes d'images identiques sont présentés dans `reconciliation.html`; chaque version a les régions numérotées, classes et polygones superposés.\n"
               f"- {len(comparison_groups)} groupes train/validation ont des paires de polygones comparées par IoU rasterisée. Il s'agit de candidats de correspondance uniquement; aucune décision de dommage identique n'est automatique.\n"
               "- Les 13 groupes restants (intra-split) ont le même affichage et le même flux d'arbitrage.\n"
               f"- {sum(x.get('future_training_action') != 'exclude_region_from_future_training' for x in anomalies)} régions hors limites restent en revue manuelle (une région approuvée comme exclusion est conservée dans le journal).\n"
               "- Le manifeste, les originaux et les corrections restent non appliqués. Conversion YOLO et entraînement en attente.\n")
    report += ("\n### Pistes géométriques des 5 groupes train / validation\n\n"
               "Seuil d'affichage des pistes: IoU rasterisée ≥ 0,10. Un faible score, ou l'absence de paire, n'établit pas qu'il s'agit d'un dommage supplémentaire. Les index de région sont locaux à chaque annotation.\n\n"
               "| Groupe | Paires candidates (train ↔ validation; IoU) | Régions sans candidat de recouvrement | Comparaison visuelle |\n|---|---|---|---|\n")
    for group in [g for g in groups_out if g["cross_split"]]:
        candidates = [p for p in group["polygon_pair_comparisons"] if p["rasterized_mask_iou"] >= 0.10]
        pair_text = "; ".join(f"r{p['left_region_index']} `{p['left_class']}` ↔ r{p['right_region_index']} `{p['right_class']}` ({p['rasterized_mask_iou']:.2f})" for p in candidates) or "aucune"
        unmatched = [rid.rsplit("#", 1)[-1] for rid, status in group["possible_additional_regions"].items() if status.startswith("no_overlap")]
        extra_text = ", ".join(f"r{x}" for x in unmatched) or "aucune"
        report += f"| `{group['group_id'][:12]}` | {pair_text} | {extra_text} | [ouvrir](visualizations/duplicate_compare_{group['group_id'][:12]}.jpg) |\n"
    (OUT / "review_report.md").write_text(report, encoding="utf-8")
    print(f"groups={len(groups_out)} cross_split={len(comparison_groups)} regions_pending={sum(a.get('future_training_action') != 'exclude_region_from_future_training' for a in anomalies)}")


def build_html(data: dict[str, Any]) -> str:
    embedded = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return r'''<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>InsurAI · Réconciliation Car Damage</title><style>
:root{font-family:Inter,system-ui,Segoe UI,sans-serif;color:#102a43;background:#f2f6fb}body{margin:0}.top{background:#102d50;color:#fff;padding:20px 26px;display:flex;justify-content:space-between;align-items:center}.top h1{font-size:21px;margin:0}.top small{color:#c7dcf2}.wrap{max-width:1500px;margin:22px auto;padding:0 18px}.notice{background:#fff5d9;border:1px solid #efd27c;padding:13px 16px;border-radius:10px;margin-bottom:15px}.nav,.box{background:#fff;border:1px solid #d5e0eb;border-radius:12px;padding:15px;margin-bottom:15px}.nav{display:flex;gap:9px;flex-wrap:wrap;align-items:center}button,select,input,textarea{font:inherit;border:1px solid #c7d4e1;border-radius:8px;padding:9px;color:#102a43;background:white}button{cursor:pointer;background:#e7f2ff;font-weight:600}button.primary{background:#155da8;color:white}.tab.active{background:#155da8;color:white}.count{margin-left:auto;color:#155da8;font-weight:700}.group{border-top:1px solid #dbe5ef;padding-top:14px;margin-top:14px}.members{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px}.member{border:1px solid #dbe5ef;border-radius:10px;padding:11px;overflow-wrap:anywhere}.stage{position:relative;background:#e8eef5;display:flex;align-items:center;justify-content:center;min-height:220px;max-height:58vh;overflow:hidden;margin:8px 0}.stage img{max-width:100%;max-height:58vh;object-fit:contain}.stage svg{position:absolute;pointer-events:none}.tags{display:flex;flex-wrap:wrap;gap:6px}.tag{display:inline-flex;gap:5px;background:#f0f5fa;padding:5px 8px;border-radius:6px;font-size:12px}.swatch{width:12px;height:12px;border-radius:3px}.regions{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:9px;margin-top:10px}.region{background:#f6f9fc;border-radius:8px;padding:10px;font-size:13px}.region select,.region input{margin-top:6px;width:100%;box-sizing:border-box}.pairs{width:100%;border-collapse:collapse;font-size:12px;margin:12px 0}.pairs th,.pairs td{text-align:left;border-bottom:1px solid #e1e9f1;padding:7px;vertical-align:top}.pairwrap{overflow:auto}.hidden{display:none!important}.small{font-size:12px;color:#627d98}.actions{display:flex;gap:9px;align-items:center;flex-wrap:wrap;margin-top:10px}.badges{display:flex;gap:8px;flex-wrap:wrap}.badge{padding:5px 9px;border-radius:20px;background:#edf4fb;font-size:12px}@media(max-width:720px){.top{display:block}.count{margin-left:0}}
</style></head><body><header class="top"><div><h1>InsurAI · Réconciliation des annotations</h1><small>Comparaison assistée, arbitrage exclusivement manuel</small></div><div class="actions"><button id="export" class="primary">Exporter les décisions JSON</button><a href="review_report.md" style="color:white">Rapport</a></div></header><main class="wrap"><div class="notice"><strong>Règle de revue :</strong> l’IoU et les contours ne font que signaler des recouvrements possibles. Ils ne déclarent pas deux régions identiques. Aucun masque n’est retenu, fusionné, corrigé ou supprimé par cette interface. Une fusion n’ajoute pas de coordonnées : elle reste « à traiter manuellement ».</div><nav class="nav"><button class="tab active" data-tab="duplicates">Doublons</button><button class="tab" data-tab="anomalies">Régions hors limites</button><select id="groupfilter"><option value="">Tous les groupes (18)</option><option value="cross">Train / validation (5)</option><option value="within">Même split (13)</option></select><input id="search" placeholder="Rechercher chemin / classe"><span id="count" class="count"></span></nav><section id="duplicates"></section><section id="anomalies" class="hidden"><div class="nav"><button id="aprev">← Précédente</button><span id="apage"></span><button id="anext">Suivante →</button></div><div id="anomalycards"></div></section></main><script>
const DATA=__DATA__;const STORE='insurai-reconciliation-v1';let decisions={};try{decisions=JSON.parse(localStorage.getItem(STORE)||'{}')}catch(e){};const $=id=>document.getElementById(id);const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));let tab='duplicates',gfilter='',anomalyPage=0;const PAGE_SIZE=10;
function persist(){try{localStorage.setItem(STORE,JSON.stringify(decisions))}catch(e){}}
function overlaySvg(member,group){let colors=['#ef4444','#2563eb','#16a34a','#eab308','#a855f7','#06b6d4','#f97316','#ec4899'];return `<svg viewBox="0 0 ${member.width} ${member.height}" preserveAspectRatio="none"><g>${member.regions.map((r,i)=>`<polygon points="${r.all_x.map((x,j)=>`${x},${r.all_y[j]}`).join(' ')}" fill="${colors[group.members.indexOf(member)%colors.length]}22" stroke="${colors[group.members.indexOf(member)%colors.length]}" stroke-width="3" vector-effect="non-scaling-stroke"><title>r${r.region_index} · ${esc(r.class)}</title></polygon>`).join('')}</g></svg>`}
function syncSvg(){document.querySelectorAll('.stage').forEach(s=>{const im=s.querySelector('img'),svg=s.querySelector('svg');if(!im||!svg)return;const f=()=>{const a=im.getBoundingClientRect(),b=s.getBoundingClientRect();svg.style.left=(a.left-b.left)+'px';svg.style.top=(a.top-b.top)+'px';svg.style.width=a.width+'px';svg.style.height=a.height+'px'};im.onload=f;requestAnimationFrame(f)})}
function filteredGroups(){let q=$('search').value.toLowerCase();return DATA.duplicate_groups.filter(g=>(!gfilter||(gfilter==='cross'?g.cross_split:!g.cross_split))&&(!q||JSON.stringify(g).toLowerCase().includes(q)))}
function renderDuplicates(){const list=filteredGroups();$('count').textContent=`${list.length} groupes`;$('duplicates').innerHTML=list.map(g=>{let d=decisions[g.group_id]||{};return `<article class="box group"><div class="badges"><span class="badge">Groupe ${g.group_id.slice(0,12)}</span><span class="badge">${g.cross_split?'Train / validation':'Même split'}</span><span class="badge">${g.members.length} copies · SHA-256 identique</span></div><div class="members">${g.members.map((m,mi)=>`<div class="member"><h3>${esc(m.split)} · ${esc(m.path)}</h3><div class="stage"><img src="../../raw/car_damage/${m.path}">${overlaySvg(m,g)}</div><div class="tags">${m.regions.map((r,ri)=>`<span class="tag"><i class="swatch" style="background:${['#ef4444','#2563eb','#16a34a','#eab308','#a855f7','#06b6d4','#f97316','#ec4899'][mi%8]}"></i>r${r.region_index}: ${esc(r.class)} · ${r.vertex_count} points</span>`).join('')}</div><div class="regions">${m.regions.map(r=>`<div class="region"><strong>${esc(r.id)}</strong><br>Classe <b>${esc(r.class)}</b> · bbox [${r.bbox_xyxy.join(', ')}]<label><br>Relation / décision <select data-region="${esc(r.id)}"><option value="pending">En attente</option><option value="same_damage">Même dommage qu’une autre région</option><option value="additional_damage">Dommage supplémentaire</option><option value="redundant_annotation">Annotation redondante</option><option value="different_damage">Dommage différent</option><option value="uncertain">Incertain</option></select></label><input data-counterpart="${esc(r.id)}" placeholder="ID région correspondante (si pertinent)"><input data-rationale="${esc(r.id)}" placeholder="Justification visible / source"></div>`).join('')}</div></div>`).join('')}</div><div class="pairwrap"><table class="pairs"><thead><tr><th>Région gauche</th><th>Région droite</th><th>IoU masques (indice)</th><th>Classe concordante</th><th>Note</th></tr></thead><tbody>${g.polygon_pair_comparisons.slice(0,80).map(p=>`<tr><td>${esc(p.left_region_id)} · ${esc(p.left_class)}</td><td>${esc(p.right_region_id)} · ${esc(p.right_class)}</td><td>${p.rasterized_mask_iou}</td><td>${p.class_agreement?'oui':'non'}</td><td>${p.exact_annotation_match?'Annotation exacte identique':p.geometric_candidate_only?'Recouvrement candidat à arbitrer':'Recouvrement faible/nul; vérifier visuellement'}</td></tr>`).join('')}</tbody></table></div><p class="small">IoU rasterisé (max 512 px). Les régions à faible recouvrement ne sont pas automatiquement déclarées « supplémentaires » : comparer image, formes et contexte.</p><label>Décision pour la référence unique <select data-group-choice="${g.group_id}"><option value="pending">En attente d’arbitrage</option>${g.members.map(m=>`<option value="${esc(m.path)}">Conserver cette annotation · ${esc(m.split)} · ${esc(m.filename)}</option>`).join('')}<option value="merge_manual">Fusion à réaliser manuellement (aucune géométrie générée)</option><option value="hold_group">Maintenir le groupe bloqué</option></select></label><label>Split unique proposé <select data-group-split="${g.group_id}"><option value="pending">En attente</option><option value="train">Train</option><option value="validation">Validation</option></select></label><textarea data-group-note="${g.group_id}" rows="2" style="width:100%;box-sizing:border-box;margin-top:8px" placeholder="Justification de la décision"></textarea><label><input type="checkbox" data-group-validated="${g.group_id}"> Décision arbitrée et validée</label><div class="actions"><button onclick="saveGroup('${g.group_id}')">Enregistrer l’arbitrage</button><span class="small" id="saved-${g.group_id}"></span></div></article>`}).join('');hydrate();syncSvg()}
function saveGroup(id){let card=[...document.querySelectorAll('.group')].find(x=>x.innerHTML.includes(id));if(!card)return;let choice=card.querySelector(`[data-group-choice="${id}"]`).value;let splitChoice=card.querySelector(`[data-group-split="${id}"]`).value;let note=card.querySelector(`[data-group-note="${id}"]`).value||'';let checked=card.querySelector(`[data-group-validated="${id}"]`).checked;let approved=checked&&choice!=='pending'&&note.trim().length>0;let regions={};card.querySelectorAll('[data-region]').forEach(s=>{let rid=s.dataset.region;let why=card.querySelector(`[data-rationale="${rid}"]`).value||'';regions[rid]={decision:s.value,counterpart_id:card.querySelector(`[data-counterpart="${rid}"]`).value||null,justification:why,validation_status:approved&&s.value!=='pending'&&why.trim().length>0?'validated':'pending'}});decisions[id]={decision_id:id,decision:choice,split_choice:splitChoice,justification:note,validation_status:approved&&splitChoice!=='pending'?'validated':'pending',regions};persist();card.querySelector(`#saved-${id}`).textContent='Sauvegardé localement; les originaux et manifestes restent inchangés.'}
function hydrate(){for(const [id,d] of Object.entries(decisions)){const card=[...document.querySelectorAll('.group')].find(x=>x.innerHTML.includes(id));if(!card)continue;const g=card.querySelector(`[data-group-choice="${id}"]`);if(g)g.value=d.decision||'pending';const split=card.querySelector(`[data-group-split="${id}"]`);if(split)split.value=d.split_choice||'pending';const note=card.querySelector(`[data-group-note="${id}"]`);if(note)note.value=d.justification||'';const check=card.querySelector(`[data-group-validated="${id}"]`);if(check)check.checked=d.validation_status==='validated';for(const [rid,v] of Object.entries(d.regions||{})){let sel=card.querySelector(`[data-region="${rid}"]`);if(sel)sel.value=v.decision||'pending';let cp=card.querySelector(`[data-counterpart="${rid}"]`);if(cp)cp.value=v.counterpart_id||'';let why=card.querySelector(`[data-rationale="${rid}"]`);if(why)why.value=v.justification||''}}}
function renderAnomalies(){let q=$('search').value.toLowerCase(),arr=DATA.anomalies.filter(a=>a.future_training_action!=='exclude_region_from_future_training'&&(!q||`${a.id} ${a.class} ${a.filename}`.toLowerCase().includes(q)));$('count').textContent=`${arr.length} régions à examiner`;$('apage').textContent=`Page ${anomalyPage+1} / ${Math.max(1,Math.ceil(arr.length/PAGE_SIZE))}`;$('aprev').disabled=anomalyPage===0;$('anext').disabled=(anomalyPage+1)*PAGE_SIZE>=arr.length;$('anomalycards').innerHTML=arr.slice(anomalyPage*PAGE_SIZE,(anomalyPage+1)*PAGE_SIZE).map(a=>{let d=decisions[a.id]||{};return `<article class="box"><h3>${esc(a.split)} · ${esc(a.filename)} · région ${a.region_index} · ${esc(a.class)}</h3><div class="members"><div class="member"><div class="stage"><img src="${a.path}"><svg viewBox="0 0 ${a.image_width} ${a.image_height}" preserveAspectRatio="none"><polygon points="${a.all_x.map((x,i)=>`${x},${a.all_y[i]}`).join(' ')}" fill="#ef444444" stroke="#ef4444" stroke-width="3" vector-effect="non-scaling-stroke"></polygon></svg></div><p class="small">Image originale + polygone. Bbox ${a.bbox_xyxy.join(', ')} · dépassement ${a.overrun_from_last_pixel_center_px}px · points ${a.point_count}</p></div><div class="member"><p>Original JSON : <code>${esc(a.annotation_source)} → ${esc(a.filename)} / regions[${a.region_index}]</code></p><p>Classe conservée : <b>${esc(a.class)}</b>. Aucun champ de coordonnées modifiable ici.</p><label>Classement manuel<select data-anomaly-choice="${esc(a.id)}"><option value="pending">En attente</option><option value="correct">Annotation correcte malgré le dépassement</option><option value="correct_required">À corriger (coordonnées à justifier)</option><option value="uncertain">Incertaine</option><option value="invalid">Invalide</option></select></label><textarea data-anomaly-note="${esc(a.id)}" rows="4" style="width:100%;box-sizing:border-box;margin-top:9px" placeholder="Justification / référence source utilisée"></textarea><label><input type="checkbox" data-anomaly-validated="${esc(a.id)}"> Décision validée</label><button onclick="saveAnomaly('${esc(a.id)}')">Enregistrer la décision</button></div></div></article>`}).join('');hydrateAnomalies();syncSvg()}
function saveAnomaly(id){let s=document.querySelector(`[data-anomaly-choice="${id}"]`),n=document.querySelector(`[data-anomaly-note="${id}"]`),v=document.querySelector(`[data-anomaly-validated="${id}"]`);decisions[id]={decision_id:id,decision:s.value,justification:n.value||'',validation_status:v.checked&&s.value!=='pending'&&n.value.trim().length>0?'validated':'pending'};persist()}
function hydrateAnomalies(){for(const [id,d] of Object.entries(decisions)){let s=document.querySelector(`[data-anomaly-choice="${id}"]`);if(!s)continue;s.value=d.decision||'pending';document.querySelector(`[data-anomaly-note="${id}"]`).value=d.justification||'';document.querySelector(`[data-anomaly-validated="${id}"]`).checked=d.validation_status==='validated'}}
document.querySelectorAll('.tab').forEach(b=>b.onclick=()=>{tab=b.dataset.tab;document.querySelectorAll('.tab').forEach(x=>x.classList.toggle('active',x===b));$('duplicates').classList.toggle('hidden',tab!=='duplicates');$('anomalies').classList.toggle('hidden',tab!=='anomalies');$('groupfilter').classList.toggle('hidden',tab!=='duplicates');render()});function render(){if(tab==='duplicates')renderDuplicates();else renderAnomalies()}$('groupfilter').onchange=e=>{gfilter=e.target.value;renderDuplicates()};$('search').oninput=()=>{anomalyPage=0;render()};$('aprev').onclick=()=>{anomalyPage=Math.max(0,anomalyPage-1);renderAnomalies()};$('anext').onclick=()=>{anomalyPage=Math.min(Math.ceil(DATA.anomalies.filter(a=>a.future_training_action!=='exclude_region_from_future_training').length/PAGE_SIZE)-1,anomalyPage+1);renderAnomalies()};$('export').onclick=()=>{const groupMap=Object.fromEntries(DATA.duplicate_groups.map(g=>[g.group_id,g]));const anomalyMap=Object.fromEntries(DATA.anomalies.map(a=>[a.id,a]));const out=[];for(const [id,d] of Object.entries(decisions)){const g=groupMap[id];if(g){for(const [mid,md] of Object.entries(d.regions||{})){let member=g.members.find(m=>m.regions.some(r=>r.id===mid));let r=member?.regions.find(x=>x.id===mid);out.push({record_type:'duplicate_region_decision',group_id:id,image_path:member?.path,split:member?.split,region_id:mid,region_index:r?.region_index,class:r?.class,original_annotation:r?.original_annotation,decision:md.decision,counterpart_id:md.counterpart_id,justification:md.justification,validation_status:md.validation_status,group_decision:d.decision,proposed_split:d.split_choice,group_justification:d.justification})}if(!Object.keys(d.regions||{}).length)out.push({record_type:'duplicate_group_decision',group_id:id,members:g.members.map(m=>({path:m.path,split:m.split,original_annotation:m.original_annotation})),decision:d.decision,justification:d.justification,validation_status:d.validation_status})}else{let a=anomalyMap[id];if(a)out.push({record_type:'out_of_bounds_region_decision',group_id:null,image_path:a.path,split:a.split,region_index:a.region_index,class:a.class,original_annotation:{all_x:a.all_x,all_y:a.all_y,class:a.class},decision:d.decision,justification:d.justification,validation_status:d.validation_status})}}const payload={schema_version:1,dataset:'Car Damage',exported_at:new Date().toISOString(),status:'human review export; not applied to raw data',decisions:out};let u=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{type:'application/json'})),a=document.createElement('a');a.href=u;a.download='car_damage_reconciliation_decisions.json';a.click();URL.revokeObjectURL(u)};
function render(){if(tab==='duplicates')renderDuplicates();else renderAnomalies()}render();
</script></body></html>'''.replace("__DATA__", embedded)


if __name__ == "__main__":
    main()
