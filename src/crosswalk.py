"""Explicit district crosswalk: every census / police / map district name (2001-2022) -> its Census 2001 district.

No fuzzy matching. A name is either identical (after removing punctuation and city/rural words) to a 2001 district,
listed below, or reported as unmapped. Districts created after 2001 go to the district they were MAINLY carved from;
where a new district had several parents this is an approximation (listed in MULTI_PARENT).
Delhi's 9 districts are one unit, and so are Mumbai + Mumbai Suburban, because police and census areas differ there.
"""
from __future__ import annotations

import re

STATE = {
    "a and n islands": "andaman and nicobar", "andaman and nicobar islands": "andaman and nicobar",
    "d and n haveli": "dadra and nagar haveli", "delhi ut": "delhi", "nct of delhi": "delhi", "odisha": "orissa",
    "puducherry": "pondicherry", "uttaranchal": "uttarakhand", "telangana": "andhra pradesh", "ladakh": "jammu and kashmir",
    "manipur excl 3 sub divisions": "manipur", "meghalya": "meghalaya", "orrisa": "orissa",
    "tn": "tamil nadu", "up": "uttar pradesh", "wb": "west bengal",
}

# state -> {2001 district: "alternative names ; new districts carved from it"}
ALT = {
    "andaman and nicobar": {"Andamans": "andaman;andaman islands;south andaman;south andamans;north and middle andaman;north;south",
                            "Nicobars": "nicobar;nicobar islands;car"},
    "andhra pradesh": {
        "Cuddapah": "ysr;y s r;annamayya", "Nellore": "sri potti sriramulu nellore", "East Godavari": "rajahmundry;kakinada;dr br ambedkar konaseema",
        "Chittoor": "tirupathi;tirupati", "Krishna": "vijayawada;ntr", "Prakasam": "prakasham", "Anantapur": "anantapuramu;ananthapuramu;sri sathya sai",
        "Visakhapatnam": "visakha;vishakhapatnam;alluri sitharama raju;anakapalli", "Mahbubnagar": "mahaboobnagar;mahaboob nagar;mahabubnagar;nagarkurnool;wanaparthy;jogulamba gadwal;narayanpet",
        "Rangareddi": "rangareddy;ranga reddy;cyberabad;rachakonda;vikarabad", "Guntur": "palnadu;bapatla", "West Godavari": "eluru",
        "Kurnool": "nandyal", "Vizianagaram": "parvathipuram manyam", "Karimnagar": "ramagundam;jagitial;rajanna siricilla", "Medak": "siddipet;sangareddy",
        "Adilabad": "kumaram bheem asifabad;nirmal", "Warangal": "jayashankar bhupalpalli;mahabubabad;mulug", "Khammam": "bhadradri kothagudem",
        "Nalgonda": "suryapet", "Nizamabad": "kamareddy"},
    "arunachal pradesh": {
        "East Kameng": "kameng east;pakkessang", "West Kameng": "kameng west", "East Siang": "siang east;siang", "West Siang": "siang west;lower siang;leparada;shiyomi",
        "Upper Siang": "siang upper", "Upper Subansiri": "subansiri upper", "Lower Subansiri": "subansiri lower;kurung kumey;kukung kumey;k kumey;kamle;kra dadi",
        "Dibang Valley": "upper dibang valley;lower dibang valley;dibang valley lower", "Lohit": "anjaw;namsai", "Tirap": "longding", "Papum Pare": "rural;capital;city"},
    "assam": {
        "North Cachar Hills": "n c hills;dima hasao", "Kamrup": "guwahati;kamrup metropolitan;kamrup metro", "Marigaon": "morigaon", "Sibsagar": "sivasagar;charaideo",
        "Dhubri": "dhuburi;south salmara", "Karbi Anglong": "hamren", "Darrang": "udalguri", "Nalbari": "baksa;baska;tamulpur", "Bongaigaon": "chirang",
        "Sonitpur": "biswanath", "Nagaon": "hojai", "Jorhat": "majuli", "Tinsukia": "sadia", "Barpeta": "bajali"},
    "bihar": {"Pashchim Champaran": "bagaha;bettiah", "Purba Champaran": "motihari", "Kaimur (Bhabua)": "bhabhua;bhabua;kaimur bhabhua;kaimur", "Bhagalpur": "naugachia",
              "Nawada": "nawadah", "Purnia": "purnea", "Jehanabad": "arwal"},
    "chhattisgarh": {
        "Dantewada": "dantewara;dakshin bastar dantewada;bijapur;bizapur;sukma", "Bastar": "jagdalpur;kondagaon;narayanpur", "Kanker": "uttar bastar kanker",
        "Kawardha": "kabirdham;kabeerdham", "Surguja": "sarguja;balrampur;surajpur", "Janjgir - Champa": "janjgir;sakti", "Rajnandgaon": "khairagarh chhuikhadan gandai;mohla manpur ambagarh chouki",
        "Raipur": "baloda bazar;balodbazar;gariyaband", "Durg": "balod;bemetara;bemetra", "Bilaspur": "mungeli;mungali;gaurela pendra marwari",
        "Raigarh": "sarangarh bilaigarh", "Koriya": "manendragarh chirmiri bharatpur"},
    "dadra and nagar haveli": {"Dadra & Nagar Haveli": "d and n haveli"},
    "goa": {"North Goa": "", "South Goa": ""},
    "gujarat": {
        "Ahmadabad": "ahmedabad;ahmedabad commr", "The Dangs": "ahwa dang;dang;dangs", "Dohad": "dahod", "Sabar Kantha": "himatnagar;sabarkantha;arvalli", "Banas Kantha": "palanpur;banaskantha",
        "Kachchh": "kutch;kutch east g;kutch west bhuj;kachchh east g;kachchh west b", "Kheda": "kheda north", "Mahesana": "mehsana", "Panch Mahals": "panchmahal;mahisagar",
        "Surat": "tapi", "Bhavnagar": "botad", "Vadodara": "chhotaudepur", "Jamnagar": "devbhumi dwarka", "Junagadh": "gir somnath", "Rajkot": "morbi"},
    "haryana": {"Hisar": "hissar;hansi", "Gurgaon": "gurugram;mewat;nuh", "Faridabad": "palwal", "Sonipat": "sonepat", "Mahendragarh": "mahendergarh",
                "Bhiwani": "charkhi dadri", "Yamunanagar": "yamuna nagar"},
    "himachal pradesh": {"Lahul & Spiti": "lahaul spiti;lahaul and spiti", "Solan": "baddipolicedist;baddi"},
    "jammu and kashmir": {
        "Baramula": "baramulla;baramula kashmir north;sopore;bandipora;bandipore", "Badgam": "budgam;bagdam", "Leh (Ladakh)": "leh;ladakh leh", "Punch": "poonch", "Rajauri": "rajouri",
        "Kupwara": "handwara;kupwara muzaffarabad", "Anantnag": "kulgam;anantnag kashmir south", "Pulwama": "awantipora;shopian;shupiyan", "Srinagar": "ganderbal",
        "Doda": "ramban;kishtwar", "Udhampur": "reasi", "Jammu": "samba"},
    "jharkhand": {
        "Pashchimi Singhbhum": "chaibasa;pashchim singhbhum;saraikela;saraikela kharsawan", "Purbi Singhbhum": "jamshedpur;purba singhbhum", "Kodarma": "koderma",
        "Lohardaga": "lohardagga", "Sahibganj": "sahebganj", "Hazaribagh": "hazaribag;ramgarh", "Pakaur": "pakur", "Ranchi": "khunti", "Palamu": "latehar", "Gumla": "simdega", "Dumka": "jamtara"},
    "karnataka": {
        "Bangalore": "bangalore commr;bengaluru;bengaluru district", "Bangalore Rural": "ramanagar;ramanagara;bangalore district", "Chamarajanagar": "chamarajnagar;chamrajnagar", "Chikmagalur": "chickmagalur;chikkamagaluru",
        "Dakshina Kannada": "dakshin kannada;dakshin kannad;mangalore;mangaluru", "Uttara Kannada": "uttar kannada;uttar kannand", "Dharwad": "hubballi dharwad;hubli dharwad", "Mysore": "mysuru;mysuru district",
        "Kolar": "k g f;cbpura;chikkaballapura;chikballapur", "Gulbarga": "kalaburgi;yadgiri;yadgir", "Bellary": "ballari;vijayanagara", "Belgaum": "belagavi;belagavi district",
        "Tumkur": "tumakuru", "Bijapur": "vijayapura", "Shimoga": "shivamogga", "Davanagere": "davangere"},
    "kerala": {"Alappuzha": "alapuzha", "Kasaragod": "kasargod", "Thiruvananthapuram": "trivandrum", "Wayanad": "wayanadu", "Pathanamthitta": "pattanamtitta"},
    "lakshadweep": {"Lakshadweep": "kavaratti"},
    "madhya pradesh": {
        "East Nimar": "khandwa;khandwa east nimar;burhanpur", "West Nimar": "khargon;khargone;khargone west nimar", "Datia": "datiya", "Narsimhapur": "narsinghpur", "Sehore": "sihore",
        "Umaria": "umariya", "Hoshangabad": "narmadapuram", "Shajapur": "agar", "Tikamgarh": "niwari", "Shahdol": "anuppur", "Guna": "ashoknagar;ashok nagar", "Sidhi": "singrauli", "Jhabua": "alirajpur"},
    "maharashtra": {
        "Ahmadnagar": "ahmednagar", "Bid": "beed", "Buldana": "buldhana", "Gondiya": "gondia", "Nashik": "nasik", "Raigarh": "raigad", "Gadchiroli": "garhchiroli",
        "Thane": "navi mumbai;palghar;mira bhayandar vasai virar", "Mumbai": "mumbai suburban;greater bombay", "Pune": "pimpri chinchwad"},
    "manipur": {"Imphal East": "east imphal;jiribam", "Imphal West": "west imphal", "Senapati": "kangpokpi", "Thoubal": "kakching", "Ukhrul": "kamjong",
                "Tamenglong": "noney", "Churachandpur": "pherzawl", "Chandel": "tengnoupal"},
    "meghalaya": {
        "West Garo Hills": "garo hills west;garo hills south w;garo hills south west;south west garo hills", "East Garo Hills": "garo hills east;garo hills north;north garo hills", "South Garo Hills": "garo hills south",
        "West Khasi Hills": "khasi hills west;khasi hills south w;khasi hills south west;south west khasi hills;eastern west khasi hills", "East Khasi Hills": "khasi hills east",
        "Jaintia Hills": "jaintia hills east;jaintia hills west;east jaintia hills;west jaintia hills", "Ri Bhoi": "ri-bhoi;bhoi"},
    "mizoram": {"Aizawl": "saitual", "Champhai": "khawzawl", "Lunglei": "hnahthial"},
    "nagaland": {"Tuensang": "kiphire;longleng", "Kohima": "peren"},
    "orissa": {
        "Anugul": "angul", "Baleshwar": "balasore", "Bargarh": "baragarh", "Ganjam": "berhampur", "Balangir": "bolangir", "Baudh": "boudh", "Debagarh": "deogarh",
        "Jagatsinghapur": "jagatsinghpur", "Jajapur": "jajpur", "Kendujhar": "keonjhar", "Khordha": "khurda;dcp bbsr;dcp bhubaneswar", "Cuttack": "dcp ctc;dcp cuttack", "Malkangiri": "malkangir",
        "Nabarangapur": "nowrangpur;nabarangpur", "Sundargarh": "rourkela", "Sonapur": "sonepur;subarnapur"},
    "pondicherry": {"Pondicherry": "puducherry"},
    "punjab": {
        "Gurdaspur": "batala;pathankot", "Bathinda": "bhatinda", "Firozpur": "ferozepur;ferozpur;fazilka", "Ludhiana": "jagraon;khanna;cp ludhiana", "Amritsar": "majitha;tarn taran;cp amritsar", "Jalandhar": "cp jalandhar",
        "Nawanshahr": "nawan shahr;nawan shehar;sbs nagar;shahid bhagat singh nagar", "Rupnagar": "ropar;sas ngr;sas nagar;s a s nagar;sahibzada ajit singh nagar", "Sangrur": "barnala;malerkotla"},
    "rajasthan": {"Chittaurgarh": "chittorgarh;pratapgarh;praapgarh", "Dhaulpur": "dholpur", "Jalor": "jalore", "Jhunjhunun": "jhunjhunu", "Alwar": "bhiwadi",
                  "Jaipur": "jaipur east;jaipur west;jaipur north;jaipur south", "Jodhpur": "jodhpur east;jodhpur west"},
    "sikkim": {"East": "gangtok east;pakyong east;east district", "North": "north sikkim;mangan north;north district", "South": "south sikkim;namchi south;south district",
               "West": "west sikkim;gyalshing west;soreng west;west district"},
    "tamil nadu": {
        "Kancheepuram": "kanchipuram;chengai;chengai anna;chennaisuburban;chengalpattu;tambaram", "Kanniyakumari": "kanyakumari", "The Nilgiris": "nilgiris", "Pudukkottai": "pudukottai", "Ramanathapuram": "ramnathapuram",
        "Sivaganga": "sivagangai", "Tirunelveli": "thirunelveli;tirunelveli kattabo;tenkasi", "Tiruvannamalai": "thiruvannamalai", "Thoothukkudi": "thoothugudi;thoothukudi", "Tiruchirappalli": "trichy;tiruchchirappalli",
        "Viluppuram": "villupuram;kallakurichi", "Dharmapuri": "krishnagiri", "Coimbatore": "tiruppur", "Vellore": "ranipet;tiruppattur", "Thiruvallur": "avadi"},
    "tripura": {"North Tripura": "north;unakoti", "South Tripura": "south;gomati", "West Tripura": "west;khowai;kowai;sipahijala"},
    "uttar pradesh": {
        "Budaun": "badaun", "Bulandshahar": "bulandshahr", "Chandauli": "chandoli", "Chitrakoot": "chitrakoot dham", "Farrukhabad": "fatehgarh", "Gautam Buddha Nagar": "gautambudh nagar", "Hathras": "mahamaya nagar",
        "Jyotiba Phule Nagar": "j p nagar;amroha", "Kheri": "khiri;lakhimpur kheri", "Mahrajganj": "maharajganj", "Rae Bareli": "raibareilly", "Siddharthnagar": "sidharthnagar;siddharth nagar", "Sant Ravidas Nagar Bhadohi": "st ravidasnagar;sant ravidas nagar;sant ravi das nagar;bhadohi",
        "Moradabad": "bhim nagar;sambhal", "Sultanpur": "csm nagar;amethi", "Ghaziabad": "panchshil nagar;hapur", "Muzaffarnagar": "prabuddh nagar;shamli", "Kanpur Dehat": "ramabai nagar;kanpur outer", "Kanpur Nagar": "kanpur;kanpur commissionarate",
        "Etah": "kanshiram nagar;kasganj", "Allahabad": "prayagraj", "Faizabad": "ayodhya", "Shrawasti": "shravasti", "Barabanki": "bara banki", "Kushinagar": "kushi nagar", "Lucknow": "lucknow grameen", "Varanasi": "vasanasi dehat"},
    "uttarakhand": {"Hardwar": "haridwar", "Garhwal": "pauri garhwal", "Dehradun": "dehra dun", "Nainital": "naini tal", "Udham Singh Nagar": "udhamsingh nagar", "Rudraprayag": "rudra prayag"},
    "west bengal": {
        "North Twenty Four Parganas": "24 parganas north;north 24 parganas;bkp cp;barrackpur pc;bidhannagar pc;barasat;basirhat;bangaon", "South Twenty Four Parganas": "24 parganas south;south 24 parganas;baruipur;diamond harbour;sundarban;twenty four parganas",
        "Barddhaman": "asansol;bdn cp;burdwan;asansol durgapur pc;purba bardhaman", "Koch Bihar": "coochbehar;kochbihar", "Darjiling": "darjeeling;siliguri pc;kalimpong", "Hugli": "hooghly;chandannagar pc", "Haora": "howrah;howrah pc",
        "Maldah": "malda", "Medinipur": "midnapur;paschim midnapur;purab midnapur;paschim medinipur;purba medinipur;purab medinipur;east midnapore;west midnapore;jhargram", "Puruliya": "purulia",
        "Jalpaiguri": "alipurduar", "Uttar Dinajpur": "islampur;raiganj", "Murshidabad": "jangipur", "Nadia": "krishnagar;ranaghat"},
}
MULTI_PARENT = ["Mewat", "Pratapgarh (Rajasthan)", "Chirang", "Baksa", "SAS Nagar", "Samba", "Tiruppur", "CSM Nagar/Amethi", "Sambhal", "Udalguri", "Botad", "Peddapalli (Ramagundam)", "Bapatla"]

# Police units that are not a territory (railway police, crime branches, state totals ...)
NON_TERRITORIAL = re.compile(
    r"total|railway|\brly\b|\bg ?r ?p\b|crime|\bc ?i ?d\b|\bs ?t ?f\b|\beow\b|economic offence|spl |i ?g ?i airport|airport|\bbieo\b|traffic|cyber (cell|crime|[a-z]+ range)|^cyber$|"
    r"border|\bsrp\b|metro|discom|irrigation|i and p|anti |intelligence|nri wing|special task|bureau|scrb|^sog$|^ssb$|^sou$|r p o|^rpo$|vigilance|spuwac|^caw$|narcotic|other units|cice|cbcid|a and n islands|w rly")
_CITY = re.compile(r"\b(commr|commissionerate|commissionarate|city|urban|rural|police district|police|district)\b")


def clean(s: str) -> str:
    s = str(s).lower().replace("&", " and ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s)).strip()


def state_key(s: str) -> str:
    s = clean(s)
    return STATE.get(s, s)


class Crosswalk:
    """units: {state_key: [2001 district names]}"""

    def __init__(self, units: dict[str, list[str]]):
        self.table: dict[tuple[str, str], str] = {}
        for st, names in units.items():
            for n in names:
                self.table[(st, clean(n).replace(" ", ""))] = n
        for st, alts in ALT.items():
            for canon, extra in alts.items():
                if canon not in units.get(st, []):
                    raise KeyError(f"{st}: '{canon}' is not a 2001 district")
                for a in filter(None, extra.split(";")):
                    self.table[(st, clean(a).replace(" ", ""))] = canon

    def unit(self, state: str, name: str) -> str | None:
        """'state|district' in 2001 boundaries, None if non-territorial or unknown."""
        st, n = state_key(state), clean(name)
        if "dadra" in st and "daman" in st:  # merged UT after 2020
            st = "daman and diu" if n in ("daman", "diu") else "dadra and nagar haveli"
        if st == "delhi":
            return None if NON_TERRITORIAL.search(n) else "delhi|Delhi"
        hit = self.table.get((st, n.replace(" ", "")))
        if hit is None and NON_TERRITORIAL.search(n):
            return None
        if hit is None:
            hit = self.table.get((st, _CITY.sub(" ", n).replace(" ", "")))
        return f"{st}|{hit}" if hit else None

    @staticmethod
    def is_territorial(name: str) -> bool:
        return not NON_TERRITORIAL.search(clean(name))
