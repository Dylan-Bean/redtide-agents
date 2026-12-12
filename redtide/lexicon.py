"""Index-time and query-time lexical bridges, never injected as source facts."""
import re

# Biomedical and oceanographic aliases; each line denotes a retrieval concept.
# The first term is also used to translate English queries for the Chinese encoder.
LEXICON = """富营养化|eutrophication|nutrient enrichment|nutrient loading
营养盐|nutrient|nutrients
氮磷比|n/p|n:p|redfield|nitrogen to phosphorus
水体分层|层化|water column stability|stable water column|stratification|thermocline|温跃层
海温|sst|sea surface temperature|ocean temperature
气候变暖|warming|climate change|气候变化
季节延长|bloom season|bloom duration
上升流|上涌|upwelling
锋面|ocean front|coastal front
暴雨|heavy rain|rainfall|stormwater|rainstorm
径流|runoff|river discharge|riverine input
海水养殖|海产养殖|aquaculture|mariculture|fish farm|fish farms
底泥|沉积物|sediment|sediments|seabed|benthic flux
内源释放|internal loading|internal release
微量元素|trace metal|trace element|micronutrient
固氮|nitrogen fixation|nitrogen-fixing|diazotroph
蓝藻|cyanobacteria|cyanobacterial|blue-green algae
混合营养|mixotrophy|mixotroph|mixotrophic
摄食|phagotrophy|ingestion|eating prey|feeding
甲藻|dinoflagellate|dinoflagellates
硅藻|diatom|diatoms
化感作用|allelochemicals|allelopathy
浮游动物|zooplankton|copepod|桡足类
捕食|grazing|predation
休眠孢囊|resting cyst|resting cysts|dormancy|越冬
辐合|convergence|convergent flow
微生物环|microbial loop|microbial food web
夜光藻|noctiluca|sea sparkle
亚历山大藻|alexandrium
麻痹性贝毒|psp|paralytic shellfish poisoning
米氏凯伦藻|karenia mikimotoi|k. mikimotoi
短凯伦藻|karenia brevis|k. brevis
东海原甲藻|prorocentrum donghaiense
中肋骨条藻|skeletonema costatum
链状裸甲藻|gymnodinium catenatum
拟菱形藻|pseudo-nitzschia|pseudo nitzschia
遥感|卫星|remote sensing|satellite|ocean color|ocean colour
叶绿素a|叶绿素|chl-a|chl a|chla|chlorophyll|chlorophyll-a
浮标|moored buoy|buoy|buoys
荧光计|fluorometer|fluorometry|fluorometers
溶解氧|dissolved oxygen|DO
显微镜|microscopy|microscope
细胞密度|cell abundance|cell density|cell counts
环境DNA|edna|environmental dna
定量PCR|qpcr|quantitative pcr
应急响应|emergency response
预警阈值|alert threshold|warning threshold
数值模型|numerical model|hydrodynamic model
机器学习|machine learning|ml
随机森林|random forest
时序|时间序列|time series
贝类毒素|shellfish toxins|shellfish poisoning
改性粘土|modified clay|clay flocculation
化学除藻|algicide|algaecide
流域管理|watershed management|catchment management
混养|polyculture|integrated multi-trophic aquaculture|imta
压载水|ballast water
赤潮毒素|algal toxin|algal toxins|phycotoxins
富集|bioaccumulation|bioconcentration
经济损失|economic loss|economic losses
缺氧|低氧区|hypoxia|oxygen depletion|dead zone
公众沟通|risk communication|public outreach
赤潮|藻华|水华|red tide|harmful algal bloom|harmful algal blooms|hab|habs
溶解无机氮|din|dissolved inorganic nitrogen
溶解无机磷|dip|dissolved inorganic phosphorus
盐度|salinity|psu
浊度|turbidity|ntu
浮游植物|phytoplankton|microalgae"""

def _pattern(term):
    return re.escape(term) if not term.isascii() else r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])"

_GROUPS = [line.split("|") for line in LEXICON.splitlines()]
_PATTERNS = [(g, re.compile("|".join(_pattern(x) for x in g if x != "DO"), re.I)) for g in _GROUPS]


def concepts(text):
    return [g for g, p in _PATTERNS if p.search(text) or ("DO" in g and re.search(r"\bDO\b", text))]


def expand(text):
    # Keep the user's original terms; prefer a compact equivalent in the other language.
    english = not re.search(r"[\u4e00-\u9fff]", text)
    extra = [g[0] if english else next((x for x in g if x.isascii()), g[0]) for g in concepts(text)]
    return text + (" " + " ".join(extra[:10]) if extra else "")


def document_aliases(row):
    focus = row["title"] + " " + " ".join(row["keywords"])
    return " ".join(dict.fromkeys(x for g in concepts(focus) for x in g if x not in focus))[:500]
