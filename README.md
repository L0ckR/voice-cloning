# Дообучение Qwen3-TTS на русской речи

Рецепт адаптирует [Qwen3-TTS 12Hz 1.7B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) к одному голосу. Скрипты готовят данные из одного экспорта Telegram, обучают LoRA, собирают самостоятельную модель CustomVoice и проверяют синтез. Для работы собранной модели исходная запись не нужна.

## Приватность

Используйте записи с согласием говорящего на обучение и выбранный способ хранения. Помечайте синтезированную речь. Держите экспорт Telegram вне рабочего дерева Git. В JSON экспорта есть личная переписка.

Все этапы после загрузки зависимостей работают с локальными весами. Скрипты не публикуют данные или модель. В каталоге `local_sft/private` появляются расшифровки, индексы и акустические коды. Коды содержат информацию, из которой можно восстановить звук. Адаптеры и готовые веса позволяют воспроизводить голос. Храните весь каталог `local_sft` как конфиденциальный. Перед отправкой кода проверяйте `git diff --cached`.

## Окружение

Команды рассчитаны на Windows PowerShell, Python 3.12 x64 и NVIDIA с поддержкой BF16. Запускайте их из корня проекта. Для распознавания используется отдельное окружение, чтобы версии библиотек Whisper и Qwen не конфликтовали.

```powershell
py -3.12 -m venv .venv
py -3.12 -m venv .tools
$train = ".\.venv\Scripts\python.exe"
$tools = ".\.tools\Scripts\python.exe"
$hf = ".\.tools\Scripts\hf.exe"
& $train -m pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
& $train -m pip install -r requirements.txt
& $tools -m pip install -r requirements-tools.txt
& $hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base
& $hf download Wespeaker/wespeaker-voxceleb-resnet34-LM voxceleb_resnet34_LM.onnx
& $hf download Systran/faster-whisper-small
& $hf download dropbox-dash/faster-whisper-large-v3-turbo
```

## Выбор записей

В Telegram Desktop экспортируйте один личный чат в формате JSON с голосовыми сообщениями. Сохраните исходную структуру каталогов. Введённые ниже номера относятся к отсортированному списку файлов и могут измениться при новом экспорте.

```powershell
$export = Read-Host "Полный путь к result.json"
& $tools recipe/prepare.py $export list
$candidate = Read-Host "Номер записи для прослушивания"
& $tools recipe/prepare.py $export list --locate $candidate
# Откройте показанный файл в папке экспорта и прослушайте его локально.
$reference = Read-Host "Номер чистого образца одного говорящего"
& $tools recipe/prepare.py $export scan --reference $reference
& $tools recipe/prepare.py $export small turbo choose
& $train recipe/encode.py $export
```

Для `scan` можно добавить `--anchor` с несколькими другими проверенными номерами через пробел. Предпочтительны цельные фразы с характерной интонацией, без музыки и чужой речи. Автоматический отбор иногда ошибается. Для следующего экспорта используйте свежий каталог `local_sft`.

- Фильтр оставляет входящие голосовые без пометки о пересылке и исключает дубликаты файлов. Из записей длительностью 6–11 секунд заранее откладывается около 10% для контроля. Число можно задать через `--holdout-size`.
- Детектор речи делит длинные сообщения по паузам. Фильтры проверяют уровень звука, долю речи и сходство с образцами по [WeSpeaker](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM).
- Две модели Whisper независимо расшифровывают фрагменты. Этап `choose` отбрасывает существенные расхождения и группирует примеры по исходным сообщениям. Примерно 10% прошедших фильтры сообщений используются при валидации. Сводка находится в `local_sft/data_stats.json`. Согласие распознавателей не гарантирует точности текста.
- Если для Whisper не хватает видеопамяти, используйте `--device cpu` на этапах `small turbo`. Запускайте кодирование и распознавание последовательно.

## Обучение и выбор эпохи

```powershell
& $train recipe/train.py --export $export --run run01 --epochs 3 --rank 16 --batch 4 --accumulate 2 --frames 96 --lr 0.00012
Get-Content local_sft/run01/history.json
$best = (Get-Content local_sft/run01/best.json -Raw | ConvertFrom-Json).epoch
& $train recipe/export_model.py --adapter "local_sft/run01/epoch-$best.safetensors" --out local_sft/model
```

Реализация опирается на [односпикерное обучение Qwen](https://github.com/QwenLM/Qwen3-TTS/tree/main/finetuning). Базовые веса заморожены. Обучаются низкоранговые поправки к проекциям внимания основного декодера и предсказателя дополнительных кодов. Вход для русского языка проверяется по установленной функции генерации. Первая группа кодов и конец последовательности предсказываются со сдвигом на один кадр. Для остальных 15 групп случайно выбирается до `--frames` кадров на пакет.

В `history.json` эпоха 0 соответствует исходной модели. Файл `best.json` указывает на обученный адаптер с наименьшей суммой основной ошибки и 0,3 дополнительной ошибки на валидационной выборке. Сравните результат с эпохой 0 и прослушайте синтез. При нехватке памяти попробуйте `--batch 2 --accumulate 4 --frames 48 --checkpointing` и новое имя запуска. Для экспорта укажите ещё не существующую папку. В неё попадут объединённые веса, конфигурация и токенизаторы.

## Озвучка и проверка

Запишите в файл UTF-8 по одному короткому абзацу на строку. Храните его вне Git. Файлы WAV нумеруются по непустым строкам, начиная с 01.

```powershell
$text = Read-Host "Путь к файлу с текстом"
& $train recipe/render.py --model local_sft/model --text $text --out local_sft/render
& $tools recipe/evaluate.py --export $export --holdout local_sft/holdout.json --text $text --out local_sft/scores.json local_sft/render
```

Для сравнения с прежней генерацией добавьте `--baseline` с путём к папке с той же нумерацией. Для проверки части абзацев укажите `--lines 1 2` в команде синтеза. Если длинная строка обрывается, разбейте её или повысьте `--max-tokens`. Модель также доступна через `Qwen3TTSModel.generate_custom_voice` с параметрами `speaker="local_voice"`, `language="Russian"` и `non_streaming_mode=True`.

Сравнение учитывает ошибки распознавания слов, попарное косинусное сходство с контрольными записями, высоту тона, паузы и темп. Сходство нельзя интерпретировать как процент узнаваемости. Для оценки интонации лучше сравнить с отдельным чтением того же текста самим говорящим.

## Тесты

```powershell
& $train -m unittest discover -s tests -v
```

Используются искусственные данные. Для проверки LoRA нужны обучающее окружение и уже загруженные базовые веса.
