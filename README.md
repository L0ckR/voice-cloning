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

## Продолжение обучения и проверка ударений

Используйте тот же экспорт, рабочий каталог и исходное разбиение. Обновите зависимости в окружении распознавания. Для повторной проверки расшифровок потребуется [GigaAM v3](https://huggingface.co/istupakov/gigaam-v3-onnx), для восстановления «ё» и разметки однозначных слов нужны [словари ruaccent](https://huggingface.co/ruaccent/accentuator/tree/main/dictionary). Скрипт проверки ударений использует [русскую модель wav2vec2](https://huggingface.co/bond005/wav2vec2-base-ru). Кэшируйте публичные файлы до работы с личными данными.

```powershell
& $tools -m pip install -r requirements-tools.txt
& $hf download istupakov/gigaam-v3-onnx v3_ctc.int8.onnx v3_vocab.txt v3_ctc.yaml config.json
& $hf download ruaccent/accentuator dictionary/accents.json.gz dictionary/omographs.json.gz dictionary/yo_homographs.json.gz dictionary/yo_words.json.gz
& $hf download bond005/wav2vec2-base-ru pytorch_model.bin config.json vocab.json preprocessor_config.json
& $tools recipe/verify.py $export
& $tools recipe/refine.py
Get-Content local_sft/refined_stats.json
```

Этап `verify` повторно распознаёт уже выбранные фрагменты, измеряет высоту тона и записывает временные метки символов. Файл `local_sft/private/giga.json` содержит речь в текстовом виде и остаётся конфиденциальным. Этап `refine` вносит короткие замены при совпадении двух независимых подсказок к основному тексту. Он сохраняет повторы, отмечает длинные паузы, отсеивает противоречивые записи и оставляет контрольные сообщения в исходных группах. Расшифровка может по-прежнему содержать ошибки, особенно пропущенные частицы и имена. Перед обучением можно проверить `refined_train.json` и `refined_val.json` локально. При ручных исправлениях держите `text` и `marked` одинаковыми, кроме знаков ударения.

Каждая эпоха включает все отобранные обычные тексты. К ним подмешивается по одной дополнительной копии части вопросов и выразительных фраз с ударениями. Для слов с неоднозначным ударением словарь пропускает разметку. У контрольных фрагментов дополнительных копий нет. Ранг должен совпадать с исходным адаптером. Оптимизатор и расписание скорости обучения запускаются заново.

```powershell
$previous = (Get-Content local_sft/run01/best.json -Raw | ConvertFrom-Json).epoch
& $train recipe/train.py --export $export --run run02 --refined --init-adapter "local_sft/run01/epoch-$previous.safetensors" --epochs 3 --rank 16 --batch 4 --accumulate 2 --frames 128 --lr 0.00004 --seed 237
Get-Content local_sft/run02/history.json
$next = (Get-Content local_sft/run02/best.json -Raw | ConvertFrom-Json).epoch
& $train recipe/export_model.py --adapter "local_sft/run02/epoch-$next.safetensors" --out local_sft/model_next
```

По умолчанию лучшая эпоха определяется на обычном тексте. Для озвучки с разметкой отдельно сравните несколько эпох и первую версию. Скорость, выразительность и ошибки в словах могут меняться в разных направлениях.

### Проверка произношения

Сделайте размеченный вариант исходного текста, сохраняя порядок строк. После ударной гласной ставится комбинируемый знак U+0301, например «звони́т». Буква «ё» считается ударной. В режиме выборочной разметки можно выделить только несколько трудных слов. Для оценки обоих вариантов возьмите один и тот же файл с эталонными ударениями.

```powershell
$marked = Read-Host "Путь к размеченному тексту"
& $train recipe/render.py --model local_sft/model_next --text $text --out local_sft/plain --seed 7501 --batch 4 --temperature 0.77
& $train recipe/render.py --model local_sft/model_next --text $marked --out local_sft/marked --seed 7501 --batch 4 --temperature 0.77
& $train recipe/align.py --text $marked --out local_sft/stress.json local_sft/plain local_sft/marked
& $tools recipe/evaluate.py --export $export --holdout local_sft/holdout.json --text $text --out local_sft/compare.json local_sft/plain local_sft/marked
```

Для `align.py` используйте нейтральные имена папок, они сохраняются в отчёте. В него попадают многосложные слова с одним отмеченным ударным слогом. Скрипт оценивает положение гласных, их длительность, энергию и высоту тона. Метки `hit` и `miss` показывают, совпадает ли наиболее выделенная гласная с ожидаемой. Метка `unclear` указывает на неустойчивое измерение. Ошибки выравнивания, вопросительная интонация и удлинение конца фразы могут исказить результат. Прослушайте подозрительные места и сравнивайте с записью того же текста самим диктором, когда такая запись есть.

## Коррекция интонации без изменения весов

В качестве основы можно оставить первую обученную модель. Сгенерируйте несколько дублей с разной пунктуацией и случайными начальными значениями. Сначала исключите пропуски и подмены слов через `evaluate.py`. Для выбора дублей используйте только обучающие примеры и проверку произношения. Отложенные сообщения оставьте для итогового сравнения. Соберите предпочтительные дубли в папке `local_sft/dry` под именами `01.wav`, `02.wav` и т. д.

Требуются результаты `verify` и `refine`. Команда `extract` использует только обучающие записи. Она сохраняет в приватном каталоге относительную высоту тона, длительность и тип фразы. Примеры делятся на утверждения, общие и специальные вопросы. Распознавание вопроса зависит от корректности пунктуации. При отборе и расчёте высоты тона используются настройки для сравнительно высокого голоса. Для другого диапазона настройте пороги в `contour.py` и `pitch.py`.

```powershell
& $tools recipe/contour.py extract $export
& $train recipe/nuclei.py --text $marked --device cuda --out local_sft/dry_grid.json local_sft/dry
$edits = @()
foreach ($n in 80,100,120,140) {
    $out = "local_sft/edit$n"
    $threshold = ($n / 100).ToString([cultureinfo]::InvariantCulture)
    & $tools recipe/contour.py apply --folder local_sft/dry --text $marked --grid local_sft/dry_grid.json --out $out --strength 0.62 --threshold $threshold
    $edits += $out
}
& $train recipe/nuclei.py --text $marked --device cuda --out local_sft/all_grid.json local_sft/dry @edits
& $tools recipe/choose_pitch.py --export $export --dry local_sft/dry --grid local_sft/all_grid.json --out local_sft/selected @edits
& $tools recipe/evaluate.py --export $export --holdout local_sft/holdout.json --text $text --out local_sft/control.json local_sft/dry local_sft/selected
```

Контур высоты выравнивается по времени звучания голоса внутри предложения. Правка Praat PSOLA ограничена 1,85 полутона в обе стороны. Параметр `threshold` задаёт нижнюю границу поправки в полутонах. Небольшие отклонения и глухие согласные остаются без изменений. Длительность сохраняется.

Для каждого абзаца `choose_pitch` отбрасывает варианты с расхождением по ударным гласным, ухудшением медианного сходства с опорными записями, косинусным сходством с исходным дублем ниже 0,98 или без улучшения среднего расстояния до целевого контура. Из остальных берётся вариант с самым большим числом совпавших ударений, при равенстве с меньшим расстоянием. Если ни один вариант не прошёл, сохраняется исходный дубль. Эти критерии эвристические. Близость контура к выбранному примеру не гарантирует естественность всей фразы.

### Проверка на слух

Подготовьте два синхронных микса с одинаковыми паузами между абзацами. В отдельном JSON-массиве укажите время начала каждого абзаца в секундах, включая начальное значение 0. Для транскрипции МФА используйте текст с тем же количеством строк и одной группой символов без пробелов на каждое слово. Слова через дефис считаются раздельно. Транскрипция задаёт цель для проверки. Границы слов и гласных вычисляются по звуку. Согласные отдельно не выравниваются.

```powershell
& $tools recipe/annotations.py --text $marked --ipa local_sft/ipa.txt --grid local_sft/selected/grid.json --offsets local_sft/offsets.json --wav local_sft/mix.wav --take selected
& $tools recipe/listen.py --text $marked --table local_sft/mix.tsv --dry local_sft/dry.mp3 --guided local_sft/mix.mp3 --out local_sft/compare.html
```

Файлы TSV и TextGrid появятся рядом с WAV. В HTML встроены обе записи и весь текст. Открывайте его локально. Нажатие на слово запускает фрагмент, переключение версии повторяет тот же отрезок.

## Синтез на телефоне и в браузере

1. [Экспортируйте веса в ONNX](mobile_export/README.md) вне репозитория.
2. [Соберите нативный APK](android/README.md) для локальной работы на CPU с текстом и файлами.
3. Для WebGPU используйте [браузерную версию](web/README.md) или [отдельный APK для запуска в Chrome](web/android/README.md).

Все клиенты принимают один и тот же комплект весов. Исходные голосовые, банк интонаций и расшифровки им не требуются. Мобильный синтез выполняется отдельно от подбора и коррекции дублей на ПК.
