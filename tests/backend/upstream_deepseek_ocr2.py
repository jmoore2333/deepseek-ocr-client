"""Verbatim excerpts of DeepSeek-OCR-2's remote modeling code (test fixture).

Source: deepseek-ai/DeepSeek-OCR-2 @ aaa02f3811945a91062062994c5c4a3f4c0af2b0,
modeling_deepseekocr2.py (https://huggingface.co/deepseek-ai/DeepSeek-OCR-2).
Copyright DeepSeek-AI, licensed under the Apache License 2.0.

- re_match .. process_image_with_refs: upstream lines 45-150.
- run_save_results_branch: its body is the body of the
  `if '<image>' in conversation[0]['content'] and save_results:` branch of
  DeepseekOCR2ForCausalLM.infer() (upstream lines 963-1029), dedented to
  function level. The function wrapper and its parameters are not upstream code.

Statements are unchanged; only trailing whitespace was stripped. Both eval()
sinks of finding F02 are here (extract_coordinates_and_label and the
'line_type' branch). tests/backend/test_eval_shadow.py loads a fresh copy of
this module per test and runs the backend's eval() guard against it.
"""
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from tqdm import tqdm
except ImportError:  # tqdm only renders progress bars here.
    def tqdm(iterable, **_kwargs):
        return iterable


def re_match(text):
    pattern = r'(<\|ref\|>(.*?)<\|/ref\|><\|det\|>(.*?)<\|/det\|>)'
    matches = re.findall(pattern, text, re.DOTALL)

    # pattern1 = r'<\|ref\|>.*?<\|/ref\|>\n'
    # new_text1 = re.sub(pattern1, '', text, flags=re.DOTALL)

    mathes_image = []
    mathes_other = []
    for a_match in matches:
        if '<|ref|>image<|/ref|>' in a_match[0]:
            mathes_image.append(a_match[0])
        else:
            mathes_other.append(a_match[0])
    return matches, mathes_image, mathes_other


def extract_coordinates_and_label(ref_text, image_width, image_height):

    try:
        label_type = ref_text[1]
        cor_list = eval(ref_text[2])
    except Exception as e:
        print(e)
        return None

    return (label_type, cor_list)


def draw_bounding_boxes(image, refs, ouput_path):

    image_width, image_height = image.size

    img_draw = image.copy()
    draw = ImageDraw.Draw(img_draw)

    overlay = Image.new('RGBA', img_draw.size, (0, 0, 0, 0))
    draw2 = ImageDraw.Draw(overlay)

    # try:
    # except IOError:
    #     try:
    #         font = ImageFont.truetype("DejaVuSans.ttf", 20)
    #     except IOError:
    font = ImageFont.load_default()

    img_idx = 0

    for i, ref in enumerate(refs):
        try:
            result = extract_coordinates_and_label(ref, image_width, image_height)
            if result:
                label_type, points_list = result

                color = (np.random.randint(0, 200), np.random.randint(0, 200), np.random.randint(0, 255))

                color_a = color + (20, )
                for points in points_list:
                    x1, y1, x2, y2 = points

                    x1 = int(x1 / 999 * image_width)
                    y1 = int(y1 / 999 * image_height)

                    x2 = int(x2 / 999 * image_width)
                    y2 = int(y2 / 999 * image_height)

                    if label_type == 'image':
                        try:
                            cropped = image.crop((x1, y1, x2, y2))
                            cropped.save(f"{ouput_path}/images/{img_idx}.jpg")
                        except Exception as e:
                            print(e)
                            pass
                        img_idx += 1

                    try:
                        if label_type == 'title':
                            draw.rectangle([x1, y1, x2, y2], outline=color, width=4)
                            draw2.rectangle([x1, y1, x2, y2], fill=color_a, outline=(0, 0, 0, 0), width=1)
                        else:
                            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
                            draw2.rectangle([x1, y1, x2, y2], fill=color_a, outline=(0, 0, 0, 0), width=1)
                        text_x = x1
                        text_y = max(0, y1 - 15)


                        text_bbox = draw.textbbox((0, 0), label_type, font=font)
                        text_width = text_bbox[2] - text_bbox[0]
                        text_height = text_bbox[3] - text_bbox[1]
                        draw.rectangle([text_x, text_y, text_x + text_width, text_y + text_height],
                                    fill=(255, 255, 255, 30))

                        draw.text((text_x, text_y), label_type, font=font, fill=color)
                    except:
                        pass
        except:
            continue
    img_draw.paste(overlay, (0, 0), overlay)
    return img_draw


def process_image_with_refs(image, ref_texts, output_path):

    result_image = draw_bounding_boxes(image, ref_texts, output_path)

    return result_image


def run_save_results_branch(tokenizer, output_ids, input_ids, image_draw, output_path):
    outputs = tokenizer.decode(output_ids[0, input_ids.unsqueeze(0).cuda().shape[1]:])
    stop_str = '<｜end▁of▁sentence｜>'

    print('='*15 + 'save results:' + '='*15)

    # # # # conv.messages[-1][-1] = outputs
    if outputs.endswith(stop_str):
        outputs = outputs[:-len(stop_str)]
    outputs = outputs.strip()

    matches_ref, matches_images, mathes_other = re_match(outputs)
    # print(matches_ref)
    result = process_image_with_refs(image_draw, matches_ref, output_path)


    for idx, a_match_image in enumerate(tqdm(matches_images, desc="image")):
        outputs = outputs.replace(a_match_image, '![](images/' + str(idx) + '.jpg)\n')

    for idx, a_match_other in enumerate(tqdm(mathes_other, desc="other")):
        outputs = outputs.replace(a_match_other, '').replace('\\coloneqq', ':=').replace('\\eqqcolon', '=:')


    # if 'structural formula' in conversation[0]['content']:
    #     outputs = '<smiles>' + outputs + '</smiles>'
    with open(f'{output_path}/result.mmd', 'w', encoding = 'utf-8') as afile:
        afile.write(outputs)

    if 'line_type' in outputs:
        import matplotlib.pyplot as plt
        lines = eval(outputs)['Line']['line']

        line_type = eval(outputs)['Line']['line_type']
        # print(lines)

        endpoints = eval(outputs)['Line']['line_endpoint']

        fig, ax = plt.subplots(figsize=(3,3), dpi=200)
        ax.set_xlim(-15, 15)
        ax.set_ylim(-15, 15)

        for idx, line in enumerate(lines):
            try:
                p0 = eval(line.split(' -- ')[0])
                p1 = eval(line.split(' -- ')[-1])

                if line_type[idx] == '--':
                    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], linewidth=0.8, color='k')
                else:
                    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], linewidth = 0.8, color = 'k')

                ax.scatter(p0[0], p0[1], s=5, color = 'k')
                ax.scatter(p1[0], p1[1], s=5, color = 'k')
            except:
                pass

        for endpoint in endpoints:

            label = endpoint.split(': ')[0]
            (x, y) = eval(endpoint.split(': ')[1])
            ax.annotate(label, (x, y), xytext=(1, 1), textcoords='offset points',
                        fontsize=5, fontweight='light')


        plt.savefig(f'{output_path}/geo.jpg')
        plt.close()

    result.save(f"{output_path}/result_with_boxes.jpg")
