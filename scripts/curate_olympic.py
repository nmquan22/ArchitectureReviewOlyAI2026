"""One-time explicit pruning; stable chapter IDs are never renumbered."""
from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parents[1]
REMOVED = {
 'cvv2': {
  39:'Event-camera acquisition/reconstruction cần sensor stream và protocol riêng; ngoài tuyến ảnh/video thông dụng của bộ luyện.',
  53:'Multi-exposure HDR phụ thuộc capture/alignment chuyên biệt; ưu tiên restoration/SR có dữ liệu và loss trực tiếp hơn.',
  54:'Light-field angular views/epipolar acquisition chuyên dụng; stereo/depth đã giữ cơ chế correspondence cần luyện.',
  60:'Learned entropy coding/rate-distortion cần codec/evaluator chuyên dụng; ngoài mục tiêu task Vision/NLP hiện tại.',
  **{n:'Scene-scale neural rendering/surface reconstruction cần camera/renderer và pipeline riêng; bỏ khỏi lộ trình Olympic hiện tại, giữ point-set learning cơ bản.' for n in range(65,71)},
  73:'Score-SDE formalism chuyên sâu; small-image DDPM vẫn được giữ làm project generative cơ bản.',
  74:'Latent diffusion cần pretraining autoencoder và generator lớn; không ưu tiên trong phạm vi một GPU và ít dữ liệu.',
  76:'Reflow/transport straightening phụ thuộc generative pipeline nhiều giai đoạn; giữ flow-matching concept ở chương 75.',
  77:'Consistency distillation/training đòi teacher/trajectory protocol riêng; chưa có baseline thi trực tiếp trong bộ này.',
  78:'ControlNet phụ thuộc pretrained diffusion backbone và control data; ngoài phạm vi scratch/task baselines hiện tại.',
  80:'Diffusion inverse-problem solver phụ thuộc pretrained prior và measurement model chuyên biệt.',
  99:'SMPL fitting/skinning cần body model và geometry supervision chuyên biệt; ngoài tuyến landmark 2D/point sets đã giữ.',
  100:'Fourier neural operator cho function-space/PDE benchmarks; chưa phải tuyến bài Vision/NLP ưu tiên của bộ luyện.'},
 'nlpv2': {
  24:'RETRO yêu cầu LM pretraining và large retrieval corpus; giữ dense/late-interaction retrieval nhỏ.',
  27:'Self-RAG yêu cầu reflection-token training và generative retrieval pipeline lớn.',
  28:'RAPTOR summary indexing là hệ thống LLM/document processing, phụ thuộc generative summarizer.',
  29:'GraphRAG indexing/global sensemaking là hệ thống LLM nhiều giai đoạn, ngoài scratch/task baselines.',
  47:'Program synthesis DSL/search chuyên biệt; ưu tiên constrained decoding và numerical/candidate reasoning đã giữ.',
  48:'CodeT5 pretraining trên source-code corpus ngoài tuyến NLP tự nhiên hiện tại.',
  49:'GraphCodeBERT cần data-flow extraction và code pretraining đặc thù.',
  52:'Compressive memory huấn luyện long-context LM chuyên sâu; giữ Transformer-XL/linear-attention nền tảng.',
  53:'LSH/reversible attention tăng độ phức tạp implementation; ngoài ưu tiên baseline thi, giữ Transformer/Performer.',
  55:'Retention LM scaling/inference chuyên sâu; giữ các encoder scratch phổ thông và SSM nền tảng.',
  58:'RWKV LM training/inference là tuyến architecture chuyên sâu ngoài priority của bộ luyện.',
  59:'Hyena long-convolution LM scaling ngoài tuyến bài ngắn/structured prediction hiện tại.',
  60:'Sparse MoE routing/distributed capacity phục vụ pretraining lớn hơn mục tiêu một GPU.',
  68:'NLLB mining/multilingual MoE phụ thuộc data/compute quy mô lớn; giữ tokenization và low-resource transduction.',
  70:'SpeechUT unification cần speech/text unit pretraining; ngoài phạm vi Vision/NLP hiện tại, cần bộ Audio riêng.',
  79:'DPO preference alignment đòi preference pairs/reference policy; ngoài supervised task pipeline hiện tại.',
  85:'Membership inference/training-data provenance là privacy audit protocol, ngoài mục tiêu luyện task hiện tại.',
  86:'DP-SGD đòi privacy accountant và privacy/utility protocol; ngoài scope scoring của bộ luyện.',
  98:'FActScore pipeline phụ thuộc atomic-fact extraction và evidence verification bằng hệ thống lớn; FEVER/evidence reasoning vẫn giữ.',
  99:'ColPali cần pretrained multimodal document model và index riêng; giữ OCR/document basics và text late interaction.',
  100:'Mass knowledge editing trên pretrained LM là mục tiêu chuyên biệt, ngoài scratch/adaptation baselines hiện tại.'}
}


def main():
    previous = ROOT/'research/olympic/selection.json'
    removed = json.loads(previous.read_text())['removed'] if previous.exists() else []
    kept = []
    for track, choices in REMOVED.items():
        path = ROOT/f'content/{track}/catalogue.json'
        items = json.loads(path.read_text())
        for item in items:
            if item['number'] not in choices:
                kept.append(item); continue
            removed.append(dict(item, reason=choices[item['number']]))
            for target in [f'content/{track}/{item["slug"]}.md', f'examples/{track}/{item["slug"]}.py',
                           f'docs/v2/{track}/{item["slug"]}.html', f'docs/v2/examples/{track}/{item["slug"]}.py',
                           f'docs/assets/papers-v2/{item["id"]}.webp']:
                (ROOT/target).unlink(missing_ok=True)
        current = [i for i in items if i['number'] not in choices]
        path.write_text(json.dumps(current, ensure_ascii=False, indent=2)+'\n')
        readme = ROOT/f'content/{track}/README.md'
        lines = [line for line in readme.read_text().splitlines() if not (re.match(r'^- (\d{3})\.', line) and int(line[2:5]) in choices)]
        lines[0] = f'# {track.upper()} — {len(current)} chương theo phạm vi Olympic AI'
        readme.write_text('\n'.join(lines)+'\n')
    removed = list({r['id']:r for r in removed}.values())
    ids = {i['id'] for i in kept}
    path = ROOT/'research/v2/figures.json'; figures = json.loads(path.read_text())
    path.write_text(json.dumps({k:v for k,v in figures.items() if k in ids}, ensure_ascii=False, indent=2)+'\n')
    path = ROOT/'research/v2/papers.json'; papers = json.loads(path.read_text())
    path.write_text(json.dumps([p for p in papers if p['id'] in ids], ensure_ascii=False, indent=2)+'\n')
    report = {'scope':'Ưu tiên ôn Olympic AI Vision/NLP một GPU; quyết định phạm vi, không tuyên bố các hướng bị bỏ không thể xuất hiện trong mọi kỳ thi.',
              'original_chapters':264, 'removed_chapters':len(removed), 'retained_chapters':64+len(kept), 'removed':removed}
    (ROOT/'research/olympic/selection.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    text = '# Rà soát phạm vi Olympic AI\n\n'+report['scope']+'\n\n'
    text += f'Giữ {64+len(kept)}/264 chương; bỏ {len(removed)} chương và code/HTML/crop tương ứng. Giữ ID cũ để links/progress còn ý nghĩa. Bản trước thay đổi vẫn có trong git history. Các chương cùng task được nối vào project chung; baseline có code không đồng nghĩa đã reproduction mọi paper.\n\n'
    text += '| ID | Chủ đề bị bỏ | Lý do |\n|---|---|---|\n'
    text += '\n'.join(f'| {r["id"]} | {r["title"]} | {r["reason"]} |' for r in removed)+'\n'
    (ROOT/'research/olympic/selection.md').write_text(text)
    print(json.dumps({k:v for k,v in report.items() if k != 'removed'}, ensure_ascii=False))


if __name__ == '__main__': main()
