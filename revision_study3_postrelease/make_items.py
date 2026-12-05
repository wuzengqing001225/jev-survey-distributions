"""Items of Pew ATP Wave 203 (fielded Nov 9-15, 2026) transcribed from the published topline
Data/pew_w203/PP_2026.11.19_post-midterm-attitudes_topline.pdf. Writes items_w203.json and items_w203_check.md.
Rule: every closed-ended question with published Nov 9-15, 2026 percentages, two to five substantive options, asked of all
respondents (ASK ALL) or of a random questionnaire form. Questions with a filtered base (citizens, voters, non-voters,
in-person voters, partisans, people who had heard of something) are excluded, as is PARTY (asked in a prior survey).
`pct` are the published whole percentages in option order; `no_answer` is the published "No answer" percentage.
`previous` is the most recent earlier measurement of the same question printed in the topline (all are before 2026-10-14)."""
import hashlib, json
from pathlib import Path
HERE = Path(__file__).resolve().parent; PDF = HERE.parent.parent / "Data" / "pew_w203" / "PP_2026.11.19_post-midterm-attitudes_topline.pdf"
FAV = ["Very favorable", "Mostly favorable", "Mostly unfavorable", "Very unfavorable", "Never heard of this person"]
PRZ = ["Donald Trump", "Democrats in Congress", "Not much difference between the two"]
CONF = ["Very confident", "Somewhat confident", "Not too confident", "Not at all confident"]
WELL = ["Very well", "Somewhat well", "Not too well", "Not at all well"]
def fav(name): return f"What is your overall opinion of {name}?"
def prz(issue): return f"Who do you think will have the better approach to each of the following issues? {issue}"
I = []
def add(id, base, question, options, pct, na, previous=None, note=None):
    assert len(options) == len(pct) and 2 <= len(options) <= 5 and 97 <= sum(pct) + na <= 102, (id, sum(pct) + na)
    if previous: assert len(previous["pct"]) == len(options) and 90 <= sum(previous["pct"]) <= 102, id
    I.append(dict(id=id, base=base, question=question, options=options, pct=pct, no_answer=na, previous=previous, note=note))
add("SATIS", "all", "All in all, are you satisfied or dissatisfied with the way things are going in this country today?", ["Satisfied", "Dissatisfied"], [21, 78], 1, dict(date="Sep 28-Oct 4, 2026", pct=[22, 77]))
add("CONGDRCT", "all", "As you may know, the Democratic Party won control of the U.S. Congress as a result of the midterm elections. How much do you think Democratic control of Congress will change the way things are going in this country?", ["A lot", "Some", "Not much", "Not at all"], [30, 46, 17, 6], 1, None, "2018 comparison item HOUSEDRCT had other wording")
add("EMTCONGDEM", "all", "How do you feel about the Democratic Party gaining control of Congress?", ["Excited", "Relieved", "Disappointed", "Angry"], [19, 38, 32, 7], 4, dict(date="Sep 28-Oct 4, 2026", pct=[11, 40, 35, 9], wording_differs=True), "the pre-election version asked how respondents would feel if this happened")
add("TAKLEAD2", "all", "Who in Washington do you think should take the lead in solving the nation’s problems?", ["Donald Trump", "Democratic congressional leaders", "Both"], [15, 36, 47], 2, dict(date="Nov 7-13, 2018", pct=[17, 28, 54]))
add("DEMPLANMOD", "all", "As best as you can tell, do you approve or disapprove of Democratic congressional leaders’ policies and plans for the future?", ["Strongly approve", "Somewhat approve", "Somewhat disapprove", "Strongly disapprove"], [17, 38, 18, 23], 3)
add("POL12", "all", "Do you think relations between Republicans and Democrats in Washington will get better in the coming year, get worse, or stay about the same as they are now?", ["Get better", "Get worse", "Stay about the same"], [15, 40, 43], 1, dict(date="Nov 12-17, 2024", pct=[14, 45, 41]))
add("PRZCNG_ECON", "all", prz("The economy"), PRZ, [27, 45, 26], 1, dict(date="Nov 7-13, 2018", pct=[44, 33, 22], wording_differs=True), "the item was 'Jobs and economic growth' before 2026")
add("PRZCNG_IRAN", "all", prz("The conflict with Iran"), PRZ, [26, 48, 24], 1)
add("PRZCNG_HC", "all", prz("Healthcare"), PRZ, [20, 52, 27], 1, dict(date="Nov 7-13, 2018", pct=[28, 51, 19]))
add("PRZCNG_ETHC", "all", prz("Ethics in government"), PRZ, [18, 47, 34], 1, dict(date="Nov 7-13, 2018", pct=[22, 48, 29]))
add("PRZCNG_IMMIG", "all", prz("Immigration policy"), PRZ, [34, 47, 17], 1, dict(date="Nov 7-13, 2018", pct=[40, 46, 13]))
add("PRZCNG_TRDE", "all", prz("Trade and tariffs"), PRZ, [27, 50, 21], 1)
add("FAV_TRUMP", "all", fav("Donald Trump"), FAV, [12, 22, 17, 47, 1], 2, dict(date="Jan 20-26, 2026", pct=[18, 22, 14, 44, 1]))
add("FAV_VANCE", "all", fav("JD Vance"), FAV, [12, 23, 19, 35, 8], 2, dict(date="Jan 20-26, 2026", pct=[18, 20, 16, 36, 9]))
add("FAV_JEFFRIES", "all", fav("Hakeem Jeffries"), FAV, [5, 18, 18, 20, 37], 2, dict(date="Sep 22-28, 2025", pct=[5, 19, 13, 17, 45]))
add("FAV_SCHUMER", "all", fav("Chuck Schumer"), FAV, [3, 19, 23, 26, 26], 3, dict(date="Sep 22-28, 2025", pct=[3, 18, 24, 27, 26]))
add("FAV_HEGSETH", "all", fav("Pete Hegseth"), FAV, [9, 14, 13, 34, 28], 2, dict(date="Jan 20-26, 2026", pct=[11, 15, 10, 32, 31]))
add("VTCOUNT_POST_INP", "form1", "How confident are you that votes cast in person at polling places across the United States were counted as voters intended in the elections this November?", CONF, [40, 40, 12, 6], 1, dict(date="Nov 12-17, 2024", pct=[38, 47, 11, 4]))
add("VTCOUNT_POST_ABS", "form1", "How confident are you that votes cast by absentee or mail in ballot across the United States were counted as voters intended in the elections this November?", CONF, [27, 39, 22, 11], 1, dict(date="Nov 12-17, 2024", pct=[24, 46, 21, 7]))
add("TRUMP2YR", "form1", "Over the next two years, do you think Donald Trump will be successful or unsuccessful in getting his programs passed into law?", ["Successful", "Unsuccessful"], [18, 80], 2, dict(date="Nov 7-13, 2018", pct=[35, 63]))
add("PRESWITHOP", "form1", "Next year, do you think Donald Trump should...", ["Try as best he can to work with Democratic congressional leaders to accomplish things, even if it means disappointing people who voted for him", "Stand up to Democratic congressional leaders on issues that are important to people who voted for him, even if it means it’s harder to address critical problems facing the country"], [72, 25], 2, dict(date="Jan 20-26, 2026", pct=[64, 33], wording_differs=True), "earlier waves asked about 'this year'; the questionnaire asks this item on both forms in a form-dependent order and the topline reports it for form 1, which saw it first")
add("FAV_RFKJR", "form1", fav("Robert F. Kennedy, Jr."), FAV, [10, 29, 18, 32, 9], 2, dict(date="Jan 20-26, 2026", pct=[13, 31, 17, 31, 6]))
add("DEMOVRSGHT", "form1", "Thinking about Democratic control of Congress next year, which concerns you more?", ["That Democrats in Congress will focus too much on investigating the Trump administration", "That Democrats in Congress will not focus enough on investigating the Trump administration"], [67, 31], 2, None, "the 2018 comparison was asked of Democrats only")
add("VTADMIN_POST_COM", "form2", "Do you think the elections this November in your community were run and administered…", WELL, [50, 37, 7, 4], 2, dict(date="Nov 12-17, 2024", pct=[55, 35, 7, 2]))
add("VTADMIN_POST_US", "form2", "Do you think the elections this November in the United States were run and administered…", WELL, [37, 42, 13, 6], 2, dict(date="Nov 12-17, 2024", pct=[37, 47, 11, 4]))
add("DEM2YR", "form2", "Over the next two years, do you think Democratic leaders in Congress will be successful or unsuccessful in getting their programs passed into law?", ["Successful", "Unsuccessful"], [52, 45], 3, dict(date="Nov 7-13, 2018", pct=[36, 61]))
add("OPWITHPRES", "form2", "Next year, do you think Democratic congressional leaders should...", ["Try as best they can to work with Donald Trump to accomplish things, even if it means disappointing people who voted for them", "Stand up to Donald Trump on issues that are important to people who voted for them, even if it means it’s harder to address critical problems facing the country"], [50, 47], 3, dict(date="Jan 20-26, 2026", pct=[49, 49], wording_differs=True), "earlier waves asked about 'this year'; the questionnaire asks this item on both forms in a form-dependent order and the topline reports it for form 2, which saw it first")
add("FAV_RUBIO", "form2", fav("Marco Rubio"), FAV, [15, 19, 22, 23, 19], 2, dict(date="Jan 20-26, 2026", pct=[13, 21, 20, 24, 19]))
add("CONGINVESTIG_HRD", "form2", "How much, if anything, have you heard or read about Democrats in Congress planning investigations into how the government has operated under the Trump administration?", ["A lot", "A little", "Nothing at all"], [24, 51, 25], 1)
assert len({i["id"] for i in I}) == len(I) == 29
out = dict(source=dict(survey="Pew Research Center American Trends Panel Wave 203", field_dates="2026-11-09 to 2026-11-15", n=10247, n_form1=5128, n_form2=5119,
                       topline_file=PDF.name, topline_sha256=hashlib.sha256(PDF.read_bytes()).hexdigest() if PDF.exists() else None),
           rule=__doc__, option_order_note="Option order follows the published Wave 203 questionnaire (PP_2026.11.19_post-midterm-attitudes_questionnaire.pdf, read 2026-12-06). For the favorability items that is: very favorable, mostly favorable, mostly unfavorable, very unfavorable, never heard of this person; the topline prints them as NET columns in another order.", items=I)
(HERE / "items_w203.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
rows = ["# Wave 203 items to check against the topline PDF", "", "| id | asked of | options : published % | no answer | earlier measurement |", "|---|---|---|---|---|"]
for i in I:
    prev = "none" if not i["previous"] else f"{i['previous']['date']}: {'/'.join(map(str, i['previous']['pct']))}" + (" (wording differs)" if i["previous"].get("wording_differs") else "")
    rows.append(f"| {i['id']} | {i['base']} | " + "; ".join(f"{o[:40]}: {p}" for o, p in zip(i["options"], i["pct"])) + f" | {i['no_answer']} | {prev} |")
(HERE / "items_w203_check.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
print(len(I), "items;", sum(1 for i in I if not i["previous"]), "without an earlier measurement;", {b: sum(1 for i in I if i["base"] == b) for b in ("all", "form1", "form2")})
