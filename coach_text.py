import json
import time
from coach_hw.contract import out_path
from people import WEIGHTS, device
from demo import TYPES

def initial_prompt(p):
    phases = p['phases']
    a, b, c, d = [phases[i] for i in ('start','backswing_end','contact','end')]
    peak = p['peak_wrist']
    return f"""Ты тренер по теннису. Напиши игроку краткий разбор на русском языке.
Удар — {TYPES[p['type']].lower()}. Данные получены с одной камеры сбоку.
В кадре {a['frame']} угол правого локтя {a['angles']['elbow']['deg']}°, при контакте в кадре {c['frame']} он {c['angles']['elbow']['deg']}°.
В конце замаха в кадре {b['frame']} угол правого колена {b['angles']['knee']['deg']}°, при контакте {c['angles']['knee']['deg']}°.
Скорость правой кисти на видео максимальна в кадре {peak['frame']} ({peak['px_s']} пикселей в секунду). При контакте она равна {c['wrist_px_s']} пикселей в секунду.
Дай ровно четыре короткие строки без заголовка и без разметки.
1. Как изменился угол локтя при подготовке к контакту? Укажи оба угла.
2. Как изменился угол колена от конца замаха до контакта? Укажи оба угла.
3. Когда относительно контакта был пик скорости кисти? Сравни номера кадров.
4. Предложи одно простое упражнение с медленным повтором движения без мяча и видеозаписью сбоку.
Не оценивай силу, точность, вращение мяча и правильность техники. Не выдумывай нормы. Максимум 85 слов."""

def second_prompt(p):
    phases = p['phases']
    contact = phases['contact']
    peak = p['peak_wrist']
    rows = []
    for key,phase,label in [('elbow','start','Угол правого локтя'),('knee','backswing_end','Угол правого колена')]:
        x = phases[phase]['angles'][key]['deg']
        y = contact['angles'][key]['deg']
        change = 'вырос' if y>x else 'уменьшился'
        rows.append(f'{label} {change} на {abs(y-x):.1f}° (с {x}° до {y}°).')
    return f"""Напиши по-русски краткий комментарий к видео форхенда. Четыре строки, пронумеруй их от 1 до 4.
В первых трёх строках сохрани смысл и все числа. Одно наблюдение в каждой строке.
1. {rows[0]} Сравниваем подготовку и контакт.
2. {rows[1]} Сравниваем конец замаха и контакт.
3. Пик скорости правой кисти был в кадре {peak['frame']}, за {contact['frame']-peak['frame']} кадр до контакта в кадре {contact['frame']}.
4. Сформулируй упражнение для игрока. Попроси его медленно повторить форхенд без мяча, записать себя сбоку и сравнить положение руки на замахе и при контакте.
Не добавляй других советов, оценок, заголовков и вводных слов. В каждой строке до 22 слов."""

def make_prompt(p):
    a,b,c = [p['phases'][s] for s in ['start','backswing_end','contact']]
    def compare(first,last,joint):
        x,y = [v['angles'][joint]['deg'] for v in (first,last)]
        return [x,y,round(y-x,1)]
    facts = {'удар':TYPES[p['type']], 'локоть от подготовки до контакта':compare(a,c,'elbow'),
             'колено от конца замаха до контакта':compare(b,c,'knee'),
             'кадр пика скорости кисти':p['peak_wrist']['frame'],'кадр контакта':c['frame']}
    return f"""Ты тренер. Обращайся прямо к теннисисту на «ты». Напиши короткий разбор удара по-русски.
Данные наблюдения сбоку. Для углов указаны начальное значение, конечное значение и изменение в градусах.
{json.dumps(facts, ensure_ascii=False)}
Ответ состоит из четырёх пронумерованных строк. Сначала напиши три наблюдения: что произошло с углом локтя, как изменился угол колена, когда был пик скорости кисти по отношению к контакту. Сохрани числа, учти знак изменения. В четвёртой строке предложи одно упражнение для самопроверки без мяча с записью на видео. Начни эту строку со слов «4. Попробуй». Не пересказывай задание. Не оценивай силу удара и вращение. До 90 слов."""

def generate_report(version=3):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    ts = time.perf_counter()
    suffix = {1:'_v1',2:'_v2',3:''}[version]
    prompt_fn = {1:initial_prompt,2:second_prompt,3:make_prompt}[version]
    prompt = prompt_fn(json.loads(out_path(6,'passport.json').read_text()))
    out_path(6,f'prompt{suffix}.txt').write_text(prompt)
    local = WEIGHTS/'qwen'
    name = str(local) if (local/'config.json').exists() else 'Qwen/Qwen3-1.7B'
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name,dtype=torch.float16).to(device()).eval()
    text = tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,
                                          add_generation_prompt=True,enable_thinking=False)
    batch = tokenizer(text,return_tensors='pt').to(device())
    with torch.inference_mode():
        output = model.generate(**batch,max_new_tokens=420,do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
    answer = tokenizer.decode(output[0,batch.input_ids.shape[1]:],skip_special_tokens=True).strip()
    out_path(6,f'report{suffix}.txt').write_text(answer+'\n')
    out_path(6,f'model_runtime{suffix}.txt').write_text(str(time.perf_counter()-ts))
    print(answer)

if __name__ == '__main__':
    generate_report()
