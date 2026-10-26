"""About & method: data sources with credits, how the model works, limitations, future work, disclaimer."""
from __future__ import annotations

import streamlit as st

import loaders
import ui
from ui import html_block, icon

ui.page_title("About & method", "How DawaSafe works",
              "A student research project on look-alike/sound-alike medicine brand names in India. "
              "Everything below runs on a normal laptop CPU from processed data files.", "info")

mode = loaders.manifest()["mode"]
h = loaders.headline()
thr = loaders.scorer()[2]


def card(icon_name: str, title: str, body: str) -> str:
    return f'<div class="ds-card"><span class="ds-icon soft">{icon(icon_name)}</span><h3>{title}</h3>{body}</div>'


ismp = ("In this public version the ISMP list of confused names is not included (licence); known confusions come "
        "from the published Indian studies only." if mode == "deploy" else
        "ISMP lists are used for model training and high-alert danger tiers under internal research use; the "
        "lists themselves are not shown or distributed.")

a, b = st.columns(2, gap="small")
a.markdown(card("doc", "Data sources", f"""
<p><b>A-Z Medicine Dataset of India</b> (Kaggle, Shudhanshu Singh): the brand catalogue (names, compositions,
manufacturers), as of about 2022.</p>
<p><b>250k Medicines: Usage, Side Effects and Substitutes</b> (Kaggle, Shudhanshu Singh): uses and therapeutic
classes. <b>Indian Medicine Data</b> (Kaggle, mohneesh7): extra composition data.</p>
<p><b>Published Indian look-alike pairs</b>: Medindia 2016, Wal 2010, Paramathma 2015, a hospital list and the Lancet
Regional Health Southeast Asia article (2024), used as test data and as "known confusion" alerts.</p>
<p><b>ISMP</b> List of Confused Drug Names and High-Alert Medications. {ismp}</p>"""), unsafe_allow_html=True)
b.markdown(card("brain", "How the model works", f"""
<p><b>1. Clean names.</b> Each product name is split into brand, suffix (Pan vs Pan-D), strength and form.</p>
<p><b>2. Compare names.</b> Candidate pairs are compared with {len(loaders.scorer()[1])} similarity measures in five groups: spelling,
sound (Soundex, Metaphone, NYSIIS), Indian-English pronunciation rules, handwriting look-alike letters
(rn/m, cl/d, a/o) and brand suffixes.</p>
<p><b>3. Score.</b> A LightGBM model, trained on international (ISMP) and published Indian confused pairs against
random and hard non-confused pairs, gives a confusability score from 0 to 1 (operating threshold {thr:.2f};
the market counts use a strict cut-off of 0.9).</p>
<p><b>4. Danger.</b> Risk = confusability x danger, where danger grows from same drug, to same class, to a
different class, to a high-alert drug. Tiers: Critical, High, Moderate, Low.</p>
<p><b>5. Explain.</b> SHAP values show which similarity group drove a score; each reason quotes a fact checked
on the names themselves.</p>"""), unsafe_allow_html=True)

st.write("")
c, d = st.columns(2, gap="small")
c.markdown(card("alert", "Limitations", """<ul>
<li>The model ranks true Indian partners only moderately well; scores are a screening aid, not a verdict.</li>
<li>Indian-pronunciation features did not improve ranking in our tests (a negative result).</li>
<li>The catalogue is from about 2022; new, renamed or withdrawn brands may be missing, and the composition of some brands has changed since.</li>
<li>Ground-truth sources are old (2010 to 2024), and some document handwriting rather than speech.</li>
<li>Prescription photos: printed text only, tested mainly on synthetic prescriptions; handwriting is not read. On bilingual prescriptions only the English medicine lines are read.</li>
<li>Packaging look-alikes (similar strips or boxes) are not covered.</li>
<li>Indian-accent rules cover common sound merges, not regional accents.</li>
<li>Context clues (strength, form, other medicines) use fixed, hand-set weights.</li>
</ul>"""), unsafe_allow_html=True)
d.markdown(card("sparkle", "Future work", """<ul>
<li><b>Strip check</b>: compare a photo of the strip you received with the prescription.</li>
<li>Reading handwritten prescriptions.</li>
<li>Packaging look-alike detection from images.</li>
<li>Regional-language pronunciation rules and Devanagari transliteration.</li>
<li>Integration with pharmacy and hospital software.</li>
<li>A larger pharmacist rating study with several raters (agreement between pharmacists).</li>
</ul>"""), unsafe_allow_html=True)

st.write("")
# Team and data credits (moved here from the footer, post-freeze UI change 2026-10-26)
e, f = st.columns(2, gap="small")
e.markdown(card("users", "Team", """
<p>Ayush Agnihotri, Varad Bachal, Pankaj Bagul, Sampada Bhange</p>
<p>Guide: Dr. Trupti Ghongade</p>
<p>Vishwakarma Institute of Technology, Pune</p>
<p>Engineering Design and Innovation project, CSE (AI &amp; ML).</p>"""), unsafe_allow_html=True)
credit_ismp = ("The ISMP List of Confused Drug Names is used only in the local research version (licence); this "
               "public version uses the published Indian pairs." if mode == "deploy" else
               "ISMP List of Confused Drug Names and ISMP High-Alert Medications (Institute for Safe Medication "
               "Practices): internal research use only; the lists are not shown or distributed.")
f.markdown(card("doc", "Data credits", f"""
<p><b>Kaggle datasets:</b> A-Z Medicine Dataset of India and 250k Medicines: Usage, Side Effects and Substitutes
(Shudhanshu Singh); Indian Medicine Data (mohneesh7). Catalogue as of about 2022.</p>
<p><b>Published Indian look-alike pairs:</b> Medindia (2016); Wal (2010); Paramathma (2015); a hospital
look-alike/sound-alike list; Neelakantan, Sharma and Kulkarni, Lancet Regional Health – Southeast Asia (2024).</p>
<p><b>ISMP:</b> {credit_ismp}</p>"""), unsafe_allow_html=True)

st.write("")
html_block(f'<div class="ds-card"><span class="ds-icon soft">{icon("shield")}</span><h3>Disclaimer</h3>'
           f'<p>{ui.esc(ui.DISCLAIMER)} DawaSafe never tells you to switch, stop or substitute a medicine. '
           "It is not a medical device and has not been clinically validated.</p></div>")
