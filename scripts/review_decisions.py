import json

A = "accept"
R = "reject"
rev = {}


def acc(cid, **kw):
    rev[cid] = {"decision": A, "reason": "verified against document text", **kw}


def rej(cid, reason):
    rev[cid] = {"decision": R, "reason": reason}


# ---- factual ----
rej(
    "F00",
    "answer mismatch: quote says the flight prototype was completed in 2025, the question asks when it was launched",
)
acc(
    "F01",
    quotes=[
        "Со 2 по 10 марта 1978 года Владимир Ремек в качестве космонавта-исследователя совершил космический полёт на космическом корабле «Союз-28»; infobox: время = 7 суток 22 часа 16 минут и 30 секунд"
    ],
    answer="В 1978 году (со 2 по 10 марта, «Союз-28»); провёл в космосе 7 суток 22 часа 16 минут 30 секунд.",
    notes="LLM quote was not verbatim (mixed two sentences); replaced with exact fragments",
)
acc(
    "F02",
    quotes=[
        "Космический аппарат с марсоходом планировали запустить в 2020 году, однако запуск был перенесён на 2022 год, а затем на 2028 год"
    ],
    answer="Первоначально планировали в 2020 году; последний перенос - на 2028 год (до этого переносили на 2022).",
    notes="quote replaced with exact sentence",
)
rej(
    "F03",
    "source document is internally inconsistent: section of Космос-356 says Космос-321 was launched 10 Aug 1970, so the answer is ambiguous",
)
acc("F04")
acc("F05")
acc("F06")
acc("F07")
rej("F08", "not self-contained: 'Когда стыковка?' names no object")
acc("F09")
rej("F10", "not self-contained: 'Какая масса спутника?' names no object")
acc("F11")
rej("F12", "not self-contained: no object named, quote is about Эхо-1 only")
rej(
    "F13",
    "wrong premise: both DS-1 launches failed (rocket accidents), the quoted date is a failed launch table row",
)
acc("F14")
acc("F15")
acc("F16")
acc("F17", notes="quote is a wiki template {{date|07|08|1970|1}}; kept as realistic dirty evidence")
acc("F18")
acc(
    "F19",
    quotes=["Запуск = 9 января 2014"],
    notes="document is inconsistent (body says deployed from ISS 28 Feb 2014); reference follows the infobox",
)
rej("F20", "ambiguous: Алмаз-Т, Алмаз-1А documents also give masses for 'Алмаз' stations")
acc(
    "F21",
    question="Какую максимальную скорость может развить корабль с термоядерным прямоточным двигателем Бассарда?",
    notes="removed 'по данным из текста' from the question",
)
acc(
    "F22",
    question="Каков апоцентр орбиты спутника «Космос-1867»?",
    answer="797 км",
    notes="question rewritten: quote gives apocenter, not launch altitude",
)
acc("F23")
acc(
    "F24",
    question="Когда премьер-министр Индии заложил первый камень космодрома Куласекарапаттинам?",
    answer="28 февраля 2024 года",
    quotes=["Первый камень в фундамент был заложен около 9:45 28 февраля."],
    notes="question names the object; quote replaced with the sentence confirming it happened",
)
acc("F25")
rej(
    "F26",
    "duplicate coverage: document 'Blue Ghost (посадочный модуль)' also states the landing date",
)
acc("F27")
acc(
    "F28",
    quotes=["18 ноября 2013 года автоматическая межпланетная станция запущена к Марсу."],
    notes="LLM quote was unrelated (loss of contact); replaced after checking the document",
)
acc(
    "F29",
    question="С какой скоростью должен лететь Interstellar Probe после гравитационного манёвра у Юпитера?",
    answer="6-7 а.е. в год",
)

# ---- compound v1 ----
rej("C00", "quote of document B is an infobox fragment that is not verbatim; question is vague")
acc(
    "C01",
    question="Какая мягкая посадка на Луну была раньше - первая советская (Луна-9) или первая американская (программа «Сервейер»), и на сколько дней?",
    answer="Раньше советская: Луна-9 села 3 февраля 1966 года, Сервейер-1 - 2 июня 1966 года, разница 119 дней.",
    notes="question rewritten into a comparison; arithmetic checked by hand (Feb 3 -> Jun 2 1966 = 119 days)",
)
for c in (
    "C02",
    "C03",
    "C04",
    "C05",
    "C06",
    "C07",
    "C08",
    "C09",
    "C10",
    "C11",
    "C12",
    "C13",
    "C14",
    "C15",
    "C17",
    "C18",
    "C19",
    "C21",
    "C22",
    "C23",
    "C24",
    "C25",
    "C26",
    "C29",
):
    pass
rej("C02", "wrong: Vostok launched Gagarin, not the first satellite; question is not compound")
rej("C03", "nonsense: no real link between SLS and the Columbia accident in the fragments")
rej("C04", "answer vague and not supported by both fragments")
rej(
    "C05",
    "not compound: definition of 'generation ship' from one document, NASA fragment irrelevant",
)
rej("C06", "nonsense: compares docking duration with 'status', hallucinated development order")
rej("C07", "quote of document B not verbatim, answer hallucinated (Райков 'worked on ...')")
rej("C08", "not self-contained: 'какая общая масса спутников?', no objects named")
rej("C09", "speculative answer, not an extractable fact")
rej("C10", "not compound: answered by one document")
rej("C11", "answer mixes unrelated launches, quote B not verbatim")
rej("C12", "nonsense arithmetic (mass + orbit height), quotes not verbatim")
rej("C13", "hallucinated: Athena II is not a crew launcher")
rej("C14", "answer hallucinated (1764 days), quotes not verbatim")
rej("C15", "answer partially hallucinated, quote B not verbatim")
acc(
    "C16",
    question="Кто был командиром экипажа первого пилотируемого полёта Starliner (Boe-CFT) и кто вошёл в экипаж корабля Crew Dragon в миссии SpaceX DM-2?",
    answer="Boe-CFT: командир Барри Уилмор (в экипаже также Сунита Уильямс); SpaceX DM-2: Даглас Хёрли и Боб Бенкен.",
    quotes=[
        "Командир экипажа = Барри Уилмор | Члены экипажа = Сунита Уильямс",
        "Члены экипажа = Даглас Хёрли и Боб Бенкен",
    ],
    tags=["conjunctive"],
    notes="question rewritten; both infobox fragments checked in the documents",
)
rej("C17", "answer vague, quote B not verbatim")
rej("C18", "answer circular, quote B not verbatim")
rej("C19", "hallucinated 'first manned flight' claim")
acc(
    "C20",
    question="Какой из астронавтов - обладателей Космической медали Почёта Конгресса пилотировал корабль Liberty Bell 7 в полёте «Меркурий-Редстоун-4»?",
    answer="Вирджил Гриссом (награждён посмертно, 1 октября 1978 года).",
    notes="question rewritten so that both documents are needed (award list + flight document)",
)
rej("C21", "quotes not verbatim, answer contains garbage text")
rej("C22", "quotes not verbatim (templates), answer speculative")
rej("C23", "question embeds the data itself, quote B not verbatim")
rej("C24", "hallucinated text ('Landsatnbhy4'), answer not supported")
rej("C25", "answer speculative, not an extractable fact")
rej("C26", "quote A not verbatim, mass claim not supported")
acc(
    "C27",
    question="На сколько суток срок активного существования спутника Фотон-М4 больше длительности полёта Бион-М №2?",
    answer="На 30 суток: Фотон-М4 - 60 суток, Бион-М №2 - 30 суток.",
    notes="question rewritten into a comparison; both infobox values checked",
)
acc(
    "C28",
    question="Какова большая тяга двигателя С5.92 разгонного блока «Фрегат» и какова масса аппарата МКА-ПН1 (Зонд-ПП) из серии МКА-ФКИ?",
    answer="Тяга 19,9 кН (большая) при массе аппарата 160 кг.",
    quotes=["Тяга = 19,9 кН (большая тяга) 13,9 кН (малая тяга)", "Масса = 160 кг"],
    tags=["conjunctive"],
    notes="two facts from two documents; lowest-quality compound type, kept as conjunctive",
)
rej("C29", "answer is a generic comparison, quote B not verbatim")

# ---- abstract ----
rej("A00", "answer invents roles not in the document; quote is a technical row")
rej("A01", "'в тексте' phrasing, quote does not answer the question")
rej("A02", "quote not verbatim, answer hallucinated about problems")
acc(
    "A03",
    question="Как отказ основного двигателя повлиял на срок службы спутника Intelsat 33e?",
    answer="Вместе с другой аномалией отказ основного двигателя сократит срок службы аппарата на 3,5 года.",
)
acc(
    "A04",
    answer="Из-за недостатка финансирования и отсутствия радиационно-стойкой электроники миссия «Лаплас» отодвинута на неопределённый срок.",
    quotes=[
        "из-за недостатка финансирования и отсутствия радиационно-стойкой электроники, миссия «Лаплас» отодвинута на неопределенный срок"
    ],
    notes="quote replaced after checking the document",
)
rej("A05", "definitional/factual question, not abstract")
rej("A06", "answer invents roles not in the document")
acc(
    "A07",
    question="Какова была основная цель запуска аппарата «Рейнджер-1» и чем он закончился?",
    answer="Основная цель - отработка вывода аппаратов программы «Рейнджер»; запуск неудачный, не удалось повторно включить двигатель второй ступени.",
)
rej("A08", "answer hallucinated, quote is a minor rename")
rej("A09", "factual list question, quote not verbatim")
rej("A10", "definitional, answer adds unsupported details")
rej(
    "A11",
    "document gives the four initial tasks but not their later change; the 'how changed' half is unsupported",
)
acc(
    "A12",
    question="В каких областях проводились научные исследования во время полёта «Союз ТМ-17» на станции «Мир»?",
    answer="В областях медицины, биологии, астрофизики, материаловедения и техники.",
)
acc(
    "A13",
    question="Какова цель образовательного проекта Space-π?",
    answer="Повысить популярность космонавтики среди российских школьников: с помощью наноспутников они могут поставить свой эксперимент на орбите и примерить профессию космического инженера.",
)
rej(
    "A14",
    "document gives only a cost argument and timing; the answer's 'debris risk' part is unsupported",
)
acc(
    "A15",
    answer="Sapphire - первый канадский военный спутник наблюдения за техногенными и природными объектами на средних и высоких орбитах (6000-40 000 км); данные используются для обновления каталога спутников США NORAD.",
)
acc(
    "A16",
    answer="Подготовить и упростить пилотируемую посадку близ южного полюса Луны в 2030-е годы с постройкой там обитаемого форпоста (Международной научной лунной станции).",
)
acc(
    "A17",
    answer="Данные с посадочных аппаратов ретранслировались на Землю через пролётные аппараты, а с аэростатных зондов - напрямую на 60-70-метровые наземные антенны.",
)
rej("A18", "two-part speculative question, answer not supported by the quote")
rej("A19", "definitional question, quote not verbatim")

# ---- negative ----
neg_ok = {
    "N00": ("SCORE",),
    "N01": ("Интеркосмос-10",),
    "N03": ("Cos-B",),
    "N11": ("UNICubeSAT",),
    "N12": ("GHOSt",),
    "N13": ("Euclid",),
    "N15": ("УР-900",),
    "N16": ("SUSIE",),
    "N17": ("PAM-D",),
    "N21": ("Союз ТМА-12М",),
}

# ---- abstract extras (after re-reading) ----
acc(
    "A10",
    question="Для чего создана Space Power Facility и чем она уникальна?",
    answer="Space Power Facility - крупнейшая в мире термальная вакуумная камера, созданная НАСА в 1969 году.",
    notes="question rewritten from 'Что такое SPF?'",
)
acc(
    "A14",
    question="Почему обсуждается затопление МКС по оценкам Роскосмоса?",
    answer="По оценкам Роскосмоса, уже к 2025 году устаревание станции приведёт к тому, что расходы на её поддержку будут сопоставимы с ценой создания новой станции.",
    quotes=[
        "По оценкам Роскосмоса, уже к 2025 году устаревание станции приведёт к тому, что расходы на её поддержку будут сопоставимы с ценой создания новой станции."
    ],
    notes="answer limited to what the document says; 'debris risk' part of the LLM answer was unsupported",
)
rev["A14"]["reason"] = "verified against document text"

# ---- compound v2 ----
acc(
    "K00",
    question="Какой из спутников, Интеркосмос-3 или Интеркосмос-17, имеет больший апоцентр и на сколько километров?",
    answer="Интеркосмос-3: апоцентр 1320 км, Интеркосмос-17: 519 км; у Интеркосмос-3 больше на 801 км.",
    tags=["numeric"],
)
acc(
    "K06",
    question="На сколько дней раньше был запущен Прогресс М-07М, чем Прогресс М-08М?",
    answer="М-07М запущен 10 сентября 2010, М-08М - 27 октября 2010; разница 47 дней.",
    tags=["numeric"],
    notes="LLM arithmetic was wrong (48 days); recomputed",
)
acc(
    "K08",
    question="Какой из аппаратов, Венера-9 или Венера-10, был запущен раньше и на сколько дней?",
    answer="Венера-9 (8 июня 1975) раньше Венеры-10 (14 июня 1975) на 6 дней.",
    tags=["numeric"],
    notes="question simplified, LLM added a meaningless date-sum",
)
acc(
    "K14",
    question="Какова суммарная длительность полётов кораблей «Союз ТМ-33» и «Союз ТМ-34»?",
    answer="195 сут 18 ч 52 мин 18 с + 198 сут 17 ч 37 мин 45 с = 394 суток 12 часов 30 минут 3 секунды.",
    tags=["numeric"],
    notes="LLM sum was wrong (63 seconds); recomputed",
)
acc(
    "K19",
    question="Какова суммарная масса спутников Sentinel-2 и Sentinel-3?",
    answer="1140 кг + 1250 кг = 2390 кг.",
    tags=["numeric"],
)
acc(
    "K25",
    question="Сколько дней прошло между запуском спутника «Космос-122» и запуском «Электро-Л № 1»?",
    answer="Космос-122 запущен 25 июня 1966, Электро-Л № 1 - 20 января 2011; разница 16 280 дней.",
    tags=["numeric"],
    notes="LLM said 1480 days; recomputed with datetime",
)
acc(
    "K26",
    question="Насколько масса спутника «Яхсат 1Б» больше массы «Экспресс АМ5»?",
    answer="Яхсат 1Б - 6000 кг, Экспресс АМ5 - 3400 кг; разница 2600 кг.",
    tags=["numeric"],
    notes="question made self-contained (LLM version was 'какая масса больше?')",
)
acc(
    "K29",
    question="Какова суммарная масса марсохода «Оппортьюнити» и орбитального аппарата «Марс Одиссей»?",
    answer="185 кг + 725 кг = 910 кг.",
    tags=["numeric"],
)
acc(
    "K33",
    question="На сколько килограммов вертолёт Advanced Mars Helicopter тяжелее Ingenuity?",
    answer="4,6 кг - 1,8 кг = 2,8 кг.",
    tags=["numeric"],
    notes="question made self-contained",
)
acc(
    "K38",
    question="Какой из аппаратов тяжелее, Меркурий-Атлас-2 или Литл Джо-5A, и на сколько?",
    answer="Меркурий-Атлас-2 тяжелее: 1154 кг против 1141 кг, на 13 кг.",
    tags=["numeric"],
    notes="question made self-contained",
)
for cid, why in {
    "K01": "compares dry mass with launch mass (different parameters), LLM arithmetic wrong",
    "K02": "not self-contained: 'какая дата запуска была раньше?'",
    "K03": "quote B not verbatim; LLM says metres vs question says centimetres",
    "K04": "not self-contained: 'что большее?'",
    "K05": "mixes dry mass of Briz with satellite mass; two sub-questions",
    "K07": "not self-contained, answered by one document",
    "K09": "nonsense question (196 vs 196,0)",
    "K10": "degenerate: both masses equal 1,05 kg",
    "K11": "nonsense: sum of longitudes",
    "K12": "orbit apocenters of probes change across phases, answer ambiguous",
    "K13": "quotes not verbatim, hallucinated reasoning",
    "K15": "degenerate: documents give the same launch time",
    "K16": "nonsense: eccentricity of Mars compared with a probe",
    "K17": "LLM arithmetic wrong, awkward duration sum",
    "K18": "valid but near-identical to K14 (kept one duration-sum question for variety)",
    "K20": "valid but near-identical to K19/K29 (mass sum)",
    "K21": "not self-contained: 'какой диаметр больше?'",
    "K22": "mixed question: death dates, answer wrong",
    "K23": "valid but date-difference type already covered by K06/K08/K25 (over-representation)",
    "K24": "compares apocenter to a range (403-490 km), no unique answer",
    "K27": "counts of launches change over time, answer ambiguous",
    "K28": "quote B is pericenter, not apocenter",
    "K30": "time intervals in templates, answer unsupported",
    "K31": "approximate masses (~2000 kg)",
    "K32": "durations in months, LLM arithmetic garbage",
    "K34": "launch date of Tianzhou-8 in the infobox is a plan, not a fact",
    "K35": "not self-contained, planned vs actual date mixed",
    "K36": "'typical mass' ambiguous, not self-contained",
    "K37": "not self-contained, apogee sum meaningless",
    "K39": "valid but near-identical to K19/K29 (mass sum)",
}.items():
    rej(cid, why)

# ---- negatives ----
import re

from rag.corpus import load_documents

docs = load_documents()
neg_notes = {
    "N00": (
        "SCORE",
        "SCORE mentioned in Курьер-1А only as a predecessor (launched 1958); mass never given",
    ),
    "N01": (
        "Интеркосмос-10",
        "only a wikilink in a list of VLF experiments in Интеркосмос-3; no mass",
    ),
    "N03": ("Cos-B", "no mentions in the corpus"),
    "N11": ("UNICubeSAT", "no mentions in the corpus"),
    "N12": ("GHOSt", "no case-sensitive mentions (case-insensitive hits are 'Blue Ghost')"),
    "N13": ("Euclid", "only a navigation link in the Solar Orbiter infobox; no launch date"),
    "N15": ("УР-900", "no mentions in the corpus"),
    "N16": ("SUSIE", "no mentions in the corpus"),
    "N17": (
        "PAM-D",
        "PAM-D appears in Дельта-3000/Минотавр-4 only as a stage designation/photo caption; mass never given",
    ),
    "N21": ("Союз ТМА-12М", "only a navigation link in Союз ТМА-13М; no date"),
}
qedits = {
    "N01": "Какова масса спутника «Интеркосмос-10»?",
    "N17": "Какова масса разгонного модуля PAM-D?",
}
for cid, (ent, note) in neg_notes.items():
    hits = sum(1 for d in docs if re.search(re.escape(ent), d.text))
    acc(
        cid,
        entity=ent,
        entity_hits=hits,
        notes=note,
        **({"question": qedits[cid]} if cid in qedits else {}),
    )
    rev[cid]["reason"] = "grep + manual check: the corpus does not contain the answer"
for cid, why in {
    "N02": "not self-contained: 'Когда был запущен Спутник?' (523 docs mention the word)",
    "N04": "false premise: Mars Telecommunications Orbiter was never launched",
    "N05": "ambiguous entity (Енисей-А1 / Енисей-2 / ракета), some documents mention plans",
    "N06": "garbled question (crew of a satellite)",
    "N07": "answerable: Союз-30 crew is in 3 documents",
    "N08": "nonsense: 'Кем разработан Кретьен, Жан-Лу?' (a person)",
    "N09": "answerable: РД-253 developer is in the Энергомаш document",
    "N10": "nonsense: 'Кто разработал Scaled Composites?'",
    "N14": "launch date of Курьер-1Б is in Курьер-1А (answerable) and the question is garbled",
    "N18": "answerable: launch listed in 'Список космических запусков СССР в 1978 году'",
    "N19": "answerable: first launch date of Titan 34D is in the 'Список ракет-носителей'",
    "N20": "launch can be inferred from docking dates in the Мир document (not clean negative)",
    "N22": "answerable: Пионер-10 is mentioned in 7 documents",
    "N23": "СПД-100 is an engine, not a satellite (false premise)",
}.items():
    rej(cid, why)
json.dump(rev, open("data/gold/review.json", "w"), ensure_ascii=False, indent=1)
print(len(rev), sum(1 for v in rev.values() if v["decision"] == "accept"))
