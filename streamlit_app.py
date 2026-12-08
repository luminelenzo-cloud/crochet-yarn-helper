"""Crochet Yarn Helper: phone-friendly web app (Streamlit version, free hosting).

Files that must sit next to this one:
  yarn_model.keras, yarn_types.csv, patterns.csv
Optional: hero.jpg (welcome picture) and a folder called stitch_photos with chain.jpg,
  slip.jpg, sc.jpg, hdc.jpg, dc.jpg, magic.jpg, hook.jpg, darning.jpg, scissors.jpg,
  markers.jpg, counter.jpg
"""
import os
import io
import base64

import numpy as np
import pandas as pd
import tensorflow as tf
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

st.set_page_config(page_title="Crochet Yarn Helper", page_icon="🧶", layout="centered")
#the app logo
ICON_URL = "https://raw.githubusercontent.com/luminelenzo-cloud/crochet-yarn-helper/main/icon.png"

components.html(f"""
<script>
const d = window.parent.document;
d.querySelectorAll('link[rel*="icon"]').forEach(e => e.remove());
for (const rel of ['icon', 'apple-touch-icon']) {{
  const l = d.createElement('link');
  l.rel = rel;
  l.href = '{ICON_URL}';
  if (rel === 'apple-touch-icon') l.sizes = '180x180';
  d.head.appendChild(l);
}}
</script>
""", height=0)
HERE = os.path.dirname(os.path.abspath(__file__))
names = ['fine', 'fluffy', 'lace', 'worsted']   # same order as training
CONFIDENCE_MIN = 0.60


# ---------------------------------------------------------------- languages
# The app includes six built-in interface languages. Yarn-table/model content
# remains as stored in the CSV files unless those data files are translated too.
LANGUAGES = {
    "English": "en", "العربية": "ar", "Français": "fr",
    "Español": "es", "Deutsch": "de", "Italiano": "it",
}

TRANSLATIONS = {
"Choose your language": {"ar":"اختر لغتك", "fr":"Choisissez votre langue", "es":"Elige tu idioma", "de":"Sprache auswählen", "it":"Scegli la lingua"},
"Choose your theme": {"ar":"اختر المظهر", "fr":"Choisissez votre thème", "es":"Elige tu tema", "de":"Design auswählen", "it":"Scegli il tema"},
"Crochet Yarn Helper": {"ar":"مساعد خيوط الكروشيه", "fr":"Assistant fils de crochet", "es":"Asistente de hilos de crochet", "de":"Häkelgarn-Assistent", "it":"Assistente per filati all’uncinetto"},
"Cozy crochet, one stitch at a time": {"ar":"كروشيه دافئ، غرزةً بعد غرزة", "fr":"Un crochet tout doux, maille après maille", "es":"Crochet acogedor, punto a punto", "de":"Gemütliches Häkeln, Masche für Masche", "it":"Uncinetto accogliente, punto dopo punto"},
"Snap any yarn to find the right hook size, learn beginner stitches, and keep your projects in one tidy place.": {"ar":"التقط صورة لأي خيط لمعرفة مقاس الإبرة المناسب، وتعلّم الغرز الأساسية، واجمع مشاريعك في مكان واحد.", "fr":"Photographiez un fil pour trouver la bonne taille de crochet, apprendre les points de base et garder vos projets au même endroit.", "es":"Fotografía cualquier hilo para encontrar el ganchillo adecuado, aprender puntos básicos y organizar tus proyectos.", "de":"Fotografiere ein Garn, finde die passende Häkelnadel, lerne Grundmaschen und verwalte deine Projekte an einem Ort.", "it":"Fotografa un filato per trovare l’uncinetto giusto, imparare i punti base e organizzare i tuoi progetti."},
"Your crochet assistant": {"ar":"مساعد الكروشيه الخاص بك", "fr":"Votre assistant crochet", "es":"Tu asistente de crochet", "de":"Dein Häkelassistent", "it":"Il tuo assistente uncinetto"},
"Yarn Helper": {"ar":"مساعد الخيوط", "fr":"Assistant fils", "es":"Asistente de hilos", "de":"Garn-Assistent", "it":"Assistente filati"},
"Start here": {"ar":"ابدأ من هنا", "fr":"Commencer ici", "es":"Empieza aquí", "de":"Hier starten", "it":"Inizia qui"},
"My work": {"ar":"أعمالي", "fr":"Mes créations", "es":"Mis trabajos", "de":"Meine Arbeiten", "it":"I miei lavori"},
"1. Choose how to add your yarn. 2. Add a clear photo. 3. Read the result below.": {"ar":"١. اختر طريقة إضافة الخيط. ٢. أضف صورة واضحة. ٣. اقرأ النتيجة أدناه.", "fr":"1. Choisissez comment ajouter votre fil. 2. Ajoutez une photo nette. 3. Consultez le résultat ci-dessous.", "es":"1. Elige cómo añadir el hilo. 2. Añade una foto clara. 3. Lee el resultado.", "de":"1. Wähle aus, wie du dein Garn hinzufügst. 2. Lade ein klares Foto hoch. 3. Lies das Ergebnis.", "it":"1. Scegli come aggiungere il filato. 2. Aggiungi una foto nitida. 3. Leggi il risultato."},
"How do you want to add your yarn?": {"ar":"كيف تريد إضافة الخيط؟", "fr":"Comment souhaitez-vous ajouter votre fil ?", "es":"¿Cómo quieres añadir el hilo?", "de":"Wie möchtest du dein Garn hinzufügen?", "it":"Come vuoi aggiungere il filato?"},
"Take a photo": {"ar":"التقط صورة", "fr":"Prendre une photo", "es":"Tomar una foto", "de":"Foto aufnehmen", "it":"Scatta una foto"},
"Upload a photo": {"ar":"حمّل صورة", "fr":"Importer une photo", "es":"Subir una foto", "de":"Foto hochladen", "it":"Carica una foto"},
"Take a photo of your yarn": {"ar":"التقط صورة للخيط", "fr":"Photographiez votre fil", "es":"Toma una foto del hilo", "de":"Fotografiere dein Garn", "it":"Fotografa il filato"},
"Choose a photo from your gallery": {"ar":"اختر صورة من معرض الصور", "fr":"Choisissez une photo dans votre galerie", "es":"Elige una foto de tu galería", "de":"Wähle ein Foto aus deiner Galerie", "it":"Scegli una foto dalla galleria"},
"Tip: good light and a close-up of the yarn work best.": {"ar":"نصيحة: استخدم إضاءة جيدة وصورة قريبة للخيط.", "fr":"Conseil : une bonne lumière et un gros plan du fil donnent de meilleurs résultats.", "es":"Consejo: usa buena luz y una foto cercana del hilo.", "de":"Tipp: Gutes Licht und eine Nahaufnahme des Garns funktionieren am besten.", "it":"Suggerimento: usa una buona luce e una foto ravvicinata del filato."},
"Your result will appear here after you add a photo.": {"ar":"ستظهر النتيجة هنا بعد إضافة صورة.", "fr":"Le résultat apparaîtra ici après l’ajout d’une photo.", "es":"El resultado aparecerá aquí después de añadir una foto.", "de":"Dein Ergebnis erscheint hier, sobald du ein Foto hinzugefügt hast.", "it":"Il risultato apparirà qui dopo aver aggiunto una foto."},
"Looking at your yarn...": {"ar":"جارٍ فحص الخيط...", "fr":"Analyse de votre fil...", "es":"Analizando el hilo...", "de":"Garn wird analysiert...", "it":"Analisi del filato..."},
"Back to welcome": {"ar":"العودة إلى البداية", "fr":"Retour à l’accueil", "es":"Volver al inicio", "de":"Zurück zur Startseite", "it":"Torna alla schermata iniziale"},
"Watch": {"ar":"شاهد", "fr":"Regarder", "es":"Ver", "de":"Ansehen", "it":"Guarda"},
"Stitches": {"ar":"الغرز", "fr":"Points", "es":"Puntos", "de":"Maschen", "it":"Punti"},
"Tools": {"ar":"الأدوات", "fr":"Outils", "es":"Herramientas", "de":"Werkzeuge", "it":"Strumenti"},
"Watch these in order, they start from the very basics.": {"ar":"شاهد هذه الدروس بالترتيب؛ فهي تبدأ من الأساسيات.", "fr":"Regardez ces vidéos dans l’ordre : elles commencent par les bases.", "es":"Mira estos vídeos en orden; empiezan desde lo más básico.", "de":"Sieh dir die Videos der Reihe nach an. Sie beginnen mit den Grundlagen.", "it":"Guarda questi video in ordine: partono dalle basi."},
"My crochet work": {"ar":"أعمالي في الكروشيه", "fr":"Mes créations au crochet", "es":"Mis trabajos de crochet", "de":"Meine Häkelarbeiten", "it":"I miei lavori all’uncinetto"},
"Photos are saved only on this phone. Nobody else can see them.": {"ar":"تُحفظ الصور على هذا الهاتف فقط. لا يمكن لأي شخص آخر رؤيتها.", "fr":"Les photos sont enregistrées uniquement sur ce téléphone. Personne d’autre ne peut les voir.", "es":"Las fotos se guardan solo en este teléfono. Nadie más puede verlas.", "de":"Fotos werden nur auf diesem Gerät gespeichert. Niemand sonst kann sie sehen.", "it":"Le foto vengono salvate solo su questo telefono. Nessun altro può vederle."},
"Name your project (optional)": {"ar":"سمِّ مشروعك (اختياري)", "fr":"Nommez votre projet (facultatif)", "es":"Pon nombre a tu proyecto (opcional)", "de":"Gib deinem Projekt einen Namen (optional)", "it":"Dai un nome al progetto (facoltativo)"},
"Add from gallery": {"ar":"إضافة من المعرض", "fr":"Ajouter depuis la galerie", "es":"Añadir desde la galería", "de":"Aus Galerie hinzufügen", "it":"Aggiungi dalla galleria"},
"Nothing saved yet. Take your first photo!": {"ar":"لا توجد صور محفوظة بعد. التقط صورتك الأولى!", "fr":"Aucune photo enregistrée. Prenez votre première photo !", "es":"Aún no hay nada guardado. ¡Toma tu primera foto!", "de":"Noch nichts gespeichert. Mach dein erstes Foto!", "it":"Non hai ancora salvato nulla. Scatta la tua prima foto!"},
"Download": {"ar":"تنزيل", "fr":"Télécharger", "es":"Descargar", "de":"Herunterladen", "it":"Scarica"},
"Delete": {"ar":"حذف", "fr":"Supprimer", "es":"Eliminar", "de":"Löschen", "it":"Elimina"},
"Delete this photo?": {"ar":"هل تريد حذف هذه الصورة؟", "fr":"Supprimer cette photo ?", "es":"¿Eliminar esta foto?", "de":"Dieses Foto löschen?", "it":"Eliminare questa foto?"},
"Saving...": {"ar":"جارٍ الحفظ...", "fr":"Enregistrement...", "es":"Guardando...", "de":"Wird gespeichert...", "it":"Salvataggio..."},
"Could not save this photo.": {"ar":"تعذّر حفظ هذه الصورة.", "fr":"Impossible d’enregistrer cette photo.", "es":"No se pudo guardar esta foto.", "de":"Dieses Foto konnte nicht gespeichert werden.", "it":"Impossibile salvare questa foto."},
"Saving is not available in this browser.": {"ar":"الحفظ غير متاح في هذا المتصفح.", "fr":"L’enregistrement n’est pas disponible dans ce navigateur.", "es":"Guardar no está disponible en este navegador.", "de":"Speichern ist in diesem Browser nicht verfügbar.", "it":"Il salvataggio non è disponibile in questo browser."},
"Hook size": {"ar":"مقاس الإبرة", "fr":"Taille du crochet", "es":"Tamaño del ganchillo", "de":"Nadelstärke", "it":"Misura dell’uncinetto"},
"Best uses": {"ar":"أفضل الاستخدامات", "fr":"Meilleures utilisations", "es":"Mejores usos", "de":"Beste Verwendung", "it":"Usi migliori"},
"Tips": {"ar":"نصائح", "fr":"Conseils", "es":"Consejos", "de":"Tipps", "it":"Consigli"},
"Tip": {"ar":"نصيحة", "fr":"Conseil", "es":"Consejo", "de":"Tipp", "it":"Consiglio"},
"Common mistake": {"ar":"خطأ شائع", "fr":"Erreur fréquente", "es":"Error común", "de":"Häufiger Fehler", "it":"Errore comune"},
"Best stitches": {"ar":"أفضل الغرز", "fr":"Meilleurs points", "es":"Mejores puntos", "de":"Beste Maschen", "it":"Punti migliori"},
"Difficulty": {"ar":"الصعوبة", "fr":"Difficulté", "es":"Dificulté", "de":"Schwierigkeit", "it":"Difficoltà"},
"Patterns": {"ar":"الأنماط", "fr":"Modèles", "es":"Patrones", "de":"Muster", "it":"Schemi"},
"No pattern added yet.": {"ar":"لم تتم إضافة أي نمط بعد.", "fr":"Aucun modèle ajouté pour le moment.", "es":"Aún no se ha añadido ningún patrón.", "de":"Noch kein Muster hinzugefügt.", "it":"Nessuno schema aggiunto."},
"Tunisian": {"ar":"الكروشيه التونسي", "fr":"Crochet tunisien", "es":"Ganchillo tunecino", "de":"Tunesisches Häkeln", "it":"Uncinetto tunisino"},
"Suitability": {"ar":"مدى الملاءمة", "fr":"Adaptation", "es":"Idoneidad", "de":"Eignung", "it":"Idoneità"},
"Care": {"ar":"العناية", "fr":"Entretien", "es":"Cuidados", "de":"Pflege", "it":"Cura"},
"Yardage": {"ar":"كمية الخيط", "fr":"Métrage", "es":"Metraje", "de":"Lauflänge", "it":"Lunghezza del filato"},
"Substitute": {"ar":"البديل", "fr":"Substitut", "es":"Sustituto", "de":"Ersatz", "it":"Sostituto"},
"Watch video": {"ar":"شاهد الفيديو", "fr":"Voir la vidéo", "es":"Ver vídeo", "de":"Video ansehen", "it":"Guarda il video"},
}

TRANSLATIONS.update({'Chain (ch)': {'ar': 'السلسلة (ch)', 'fr': 'Maille en l’air (ch)', 'es': 'Cadena (cad)', 'de': 'Luftmasche (LM)', 'it': 'Catenella (cat)'}, 'The base of every project': {'ar': 'أساس كل مشروع', 'fr': 'La base de chaque projet', 'es': 'La base de cada proyecto', 'de': 'Die Grundlage jedes Projekts', 'it': 'La base di ogni progetto'}, 'Slip stitch (sl st)': {'ar': 'غرزة منزلقة (sl st)', 'fr': 'Maille coulée (mc)', 'es': 'Punto raso (pr)', 'de': 'Kettmasche (KM)', 'it': 'Maglia bassissima (mbss)'}, 'Joins rounds and finishes the edge': {'ar': 'تصل بين الدوائر وتنهي الحواف', 'fr': 'Assemble les tours et termine le bord', 'es': 'Une vueltas y remata el borde', 'de': 'Verbindet Runden und beendet den Rand', 'it': 'Unisce i giri e rifinisce il bordo'}, 'Single crochet (sc)': {'ar': 'غرزة الحشو (sc)', 'fr': 'Maille serrée (ms)', 'es': 'Punto bajo (pb)', 'de': 'Feste Masche (fM)', 'it': 'Maglia bassa (mb)'}, 'The easiest stitch, tight and dense': {'ar': 'أسهل غرزة، متماسكة وكثيفة', 'fr': 'Le point le plus simple, serré et dense', 'es': 'El punto más fácil, firme y compacto', 'de': 'Die einfachste, feste und dichte Masche', 'it': 'Il punto più semplice, fitto e compatto'}, 'Half double crochet (hdc)': {'ar': 'نصف عمود (hdc)', 'fr': 'Demi-bride (demi-br)', 'es': 'Medio punto alto (mpa)', 'de': 'Halbes Stäbchen (hStb)', 'it': 'Mezza maglia alta (mma)'}, 'Between single and double crochet': {'ar': 'بين غرزة الحشو والعمود', 'fr': 'Entre la maille serrée et la bride', 'es': 'Entre el punto bajo y el alto', 'de': 'Zwischen fester Masche und Stäbchen', 'it': 'Tra maglia bassa e maglia alta'}, 'Double crochet (dc)': {'ar': 'غرزة العمود (dc)', 'fr': 'Bride (br)', 'es': 'Punto alto (pa)', 'de': 'Stäbchen (Stb)', 'it': 'Maglia alta (ma)'}, 'Taller stitch, works up fast': {'ar': 'غرزة أطول وسريعة الإنجاز', 'fr': 'Un point plus haut, qui monte vite', 'es': 'Un punto más alto que avanza rápido', 'de': 'Eine höhere Masche, die schnell wächst', 'it': 'Un punto più alto e veloce da lavorare'}, 'Magic ring': {'ar': 'الحلقة السحرية', 'fr': 'Cercle magique', 'es': 'Anillo mágico', 'de': 'Fadenring', 'it': 'Anello magico'}, 'Starts round pieces like plushies': {'ar': 'تبدأ بها القطع الدائرية مثل الدمى', 'fr': 'Commence les ouvrages ronds comme les peluches', 'es': 'Inicia piezas redondas como los muñecos', 'de': 'Beginnt runde Teile wie Kuscheltiere', 'it': 'Avvia lavori rotondi come i pupazzi'}, 'Crochet hook': {'ar': 'إبرة الكروشيه', 'fr': 'Crochet', 'es': 'Ganchillo', 'de': 'Häkelnadel', 'it': 'Uncinetto'}, 'The size is on your yarn label': {'ar': 'ستجد المقاس على ملصق الخيط', 'fr': 'La taille est indiquée sur l’étiquette du fil', 'es': 'El tamaño aparece en la etiqueta del hilo', 'de': 'Die Größe steht auf dem Garnetikett', 'it': 'La misura è indicata sull’etichetta del filato'}, 'Darning needle': {'ar': 'إبرة خياطة الصوف', 'fr': 'Aiguille à laine', 'es': 'Aguja lanera', 'de': 'Wollnadel', 'it': 'Ago da lana'}, 'Also called a yarn needle, for weaving in ends': {'ar': 'تُسمّى أيضًا إبرة الصوف، لإخفاء الأطراف', 'fr': 'Aussi appelée aiguille à laine, pour rentrer les fils', 'es': 'También llamada aguja lanera, para esconder los extremos', 'de': 'Auch Wollnadel genannt, zum Vernähen der Fäden', 'it': 'Chiamato anche ago da lana, per nascondere le estremità'}, 'Scissors': {'ar': 'مقص', 'fr': 'Ciseaux', 'es': 'Tijeras', 'de': 'Schere', 'it': 'Forbici'}, 'Small and sharp': {'ar': 'صغير وحاد', 'fr': 'Petits et bien aiguisés', 'es': 'Pequeñas y afiladas', 'de': 'Klein und scharf', 'it': 'Piccole e affilate'}, 'Stitch markers': {'ar': 'علامات الغرز', 'fr': 'Marqueurs de mailles', 'es': 'Marcadores de puntos', 'de': 'Maschenmarkierer', 'it': 'Marcapunti'}, 'Mark the start of a round': {'ar': 'تحدد بداية الجولة', 'fr': 'Marquent le début d’un tour', 'es': 'Marcan el inicio de una vuelta', 'de': 'Markieren den Rundenanfang', 'it': 'Segnano l’inizio del giro'}, 'Row counter': {'ar': 'عداد الصفوف', 'fr': 'Compte-rangs', 'es': 'Contador de vueltas', 'de': 'Reihenzähler', 'it': 'Contagiri'}, 'Keeps track of your rows': {'ar': 'يساعدك على تتبع الصفوف', 'fr': 'Permet de suivre vos rangs', 'es': 'Te ayuda a contar las vueltas', 'de': 'Behält den Überblick über deine Reihen', 'it': 'Tiene traccia dei tuoi giri'}})

def tr(text):
    code = st.session_state.get("language_code", "en")
    return TRANSLATIONS.get(text, {}).get(code, text)



# ---------------------------------------------------------------- data + model

def clean_columns(df):
    """Fix header typos and spacing so the code always finds the right columns."""
    cols = []
    for c in df.columns:
        c = str(c).strip().lower().replace(' ', '_')
        if c in ('class_nam', 'group'):
            c = 'class_name'
        if c.startswith('best_uses'):
            c = 'best_uses'
        cols.append(c)
    df.columns = cols
    return df


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(os.path.join(HERE, 'yarn_model.keras'))


@st.cache_data
def load_tables():
    yarn = clean_columns(pd.read_csv(os.path.join(HERE, 'yarn_types.csv')).fillna(''))
    patterns = clean_columns(pd.read_csv(os.path.join(HERE, 'patterns.csv')).fillna(''))
    return yarn, patterns


def g(row, col):
    """Safe getter: returns '' if the column does not exist."""
    return row[col] if col in row.index else ''


def get_patterns(ids_text, patterns):
    """Turn 'WO01, WO02' into a list of markdown links found in the Patterns sheet."""
    ids = [i.strip() for i in str(ids_text).split(',') if i.strip()]
    lines = []
    for pid in ids:
        match = patterns[patterns['pattern_id'] == pid]
        if match.empty:
            continue
        p = match.iloc[0]
        lines.append(f"- [{p['title']}]({p['url']}) ({p['source']}, {p['difficulty']})")
    return lines


def predict(pil_img):
    """Returns (message, data). data is None when there is nothing to show."""
    model = load_model()
    yarn, patterns = load_tables()

    arr = np.array(pil_img.convert('RGB'))
    arr = tf.image.resize(arr, (224, 224)).numpy().astype('float32')
    pred = model.predict(np.expand_dims(arr, 0), verbose=0)[0]
    best = int(np.argmax(pred))
    conf = float(pred[best])

    if conf < CONFIDENCE_MIN:
        return "I'm not sure, try another photo with better lighting.", None

    match = yarn[yarn['class_name'] == names[best]]
    if match.empty:
        return f"The model says '{names[best]}' but that name is not in your yarn_types table.", None
    r = match.iloc[0]

    data = {
        'title': f"{g(r, 'display_name')} yarn",
        'conf': conf,
        'hook': f"{g(r, 'hook_min_mm')} to {g(r, 'hook_max_mm')} mm",
        'uses': g(r, 'best_uses'),
        'stitches': g(r, 'best_stitches'),
        'difficulty': f"{g(r, 'difficulty')} ({g(r, 'difficulty_reason')})",
        'tip': g(r, 'tip'),
        'mistake': g(r, 'common_mistakes'),
        'substitute': g(r, 'substitute_yarn'),
        'yardage': g(r, 'yardage_estimate'),
        'care': g(r, 'care'),
        'patterns': get_patterns(g(r, 'pattern_ids'), patterns),
        'tun_suit': g(r, 'tunisian_suitability'),
        'tun_uses': g(r, 'tunisian_best_uses'),
        'tun_stitches': g(r, 'tunisian_stitches'),
        'tun_tip': g(r, 'tunisian_tip'),
        'tun_links': get_patterns(g(r, 'tunisian_pattern_ids'), patterns),
    }
    return "", data


# ---------------------------------------------------------------- design

FONT = "@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;700;800&display=swap');"


def icon(s):
    return (f'<svg width="{s}" height="{s}" viewBox="0 0 100 100" aria-label="logo">'
            '<rect width="100" height="100" rx="24" fill="#1E4D3B"/>'
            '<path d="M22 84L78 24" stroke="#fff" stroke-width="7" stroke-linecap="round"/>'
            '<path d="M78 24c2-3 8-3 8 1.5 0 3.5-4.5 4-6.5 1.5" fill="none" stroke="#fff" stroke-width="4" stroke-linecap="round"/>'
            '<circle cx="46" cy="58" r="25" fill="#E9F0E4"/>'
            '<path d="M27 48c10 5 28 5 40-2M24 60c12 5 30 5 44-2M38 36c4 14 3 30-3 44" fill="none" stroke="#1E4D3B" stroke-opacity=".55" stroke-width="2.4" stroke-linecap="round"/>'
            '<path d="M68 52c8-2 6-12 14-14" fill="none" stroke="#E9F0E4" stroke-width="3" stroke-linecap="round"/></svg>')


def ball(c, s, r, pos, d):
    return (f'<svg class="fl" style="{pos};--r:{r}deg;animation-delay:{d}s" width="{s}" height="{s}" viewBox="0 0 24 24">'
            f'<circle cx="12" cy="12" r="10.5" fill="{c}"/>'
            '<path d="M4 9c5 2 11 2 16-1M3 14c6 2 12 2 18-1M9 2.5c1.5 6 1 13-1 19" fill="none" stroke="#1F2A24" stroke-opacity=".35" stroke-width="1.1" stroke-linecap="round"/></svg>')


def hook(c, s, r, pos, d):
    return (f'<svg class="fl" style="{pos};--r:{r}deg;animation-delay:{d}s" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke-linecap="round">'
            f'<path d="M4 20L16 8" stroke="{c}" stroke-width="3.6"/>'
            '<path d="M16 8l2.6-2.6c1-1 2.6 0 1.8 1.3-.6.9-1.8.6-2.1 0" stroke="#1F2A24" stroke-width="1.6"/></svg>')


def strand(c, w, r, pos, d):
    return (f'<svg class="fl" style="{pos};--r:{r}deg;animation-delay:{d}s" width="{w}" height="{w // 2}" viewBox="0 0 90 45" fill="none" stroke="{c}" stroke-width="3.4" stroke-linecap="round">'
            '<path d="M4 32c14-28 24 14 38-6s24-14 44-8"/></svg>')


DECOR = (ball("#9DB58F", 62, -12, "left:10px;top:12px", 0) + hook("#C77B5A", 70, 28, "right:12px;top:12px", 1)
         + ball("#C77B5A", 40, 10, "right:22px;top:130px", 2) + strand("#6E8F72", 84, -8, "left:4px;top:110px", 1.5))


def hero_page():
    """Welcome card. If hero.jpg (or png/webp) exists next to this file, it is used as the picture."""
    art = ''
    for ext in ('jpg', 'jpeg', 'png', 'webp'):
        p = os.path.join(HERE, f'hero.{ext}')
        if os.path.exists(p):
            im = Image.open(p).convert('RGB')
            im.thumbnail((900, 900))
            buf = io.BytesIO()
            im.save(buf, 'JPEG', quality=82)
            b64 = base64.b64encode(buf.getvalue()).decode()
            art = '<img src="data:image/jpeg;base64,' + b64 + '" style="width:100%;height:100%;object-fit:cover">'
            break
    if not art:
        art = DECOR + '<div class="mid">' + icon(72) + '</div>'
    css = '<style>' + FONT + """
body {margin:0; background:transparent; font-family:'Plus Jakarta Sans',sans-serif; color:#1F2A24;}
.card {background:#fff; border-radius:28px; padding:16px; text-align:center; box-shadow:0 6px 24px rgba(30,77,59,.10);}
.art {position:relative; height:230px; border-radius:20px; overflow:hidden; background:#EEF2E8;}
.mid {position:absolute; left:0; right:0; top:80px;}
.mid svg {display:block; margin:0 auto;}
h1 {margin:16px 0 6px; font-size:24px; line-height:1.2; font-weight:800;}
p {margin:0; font-size:14px; line-height:1.5; color:#5F6B63;}
.fl {position:absolute; transform:rotate(var(--r)); animation:fl 5s ease-in-out infinite;}
@keyframes fl {0%,100%{transform:translateY(0) rotate(var(--r))} 50%{transform:translateY(-10px) rotate(var(--r))}}
@media (prefers-reduced-motion: reduce) {.fl {animation:none;}}
</style>"""
    body = ('<div class="card"><div class="art">' + art + '</div>'
            f'<h1>{tr("Cozy crochet, one stitch at a time")}</h1>'
            f'<p>{tr("Snap any yarn to find the right hook size, learn beginner stitches, and keep your projects in one tidy place.")}</p></div>')
    return css + body


def banner():
    return ('<div style="display:flex;align-items:center;gap:10px;padding:4px 2px 14px">' + icon(40) +
            f'<div style="font-weight:800;font-size:20px;color:#1F2A24">{tr("Crochet Yarn Helper")}</div></div>')

PAGE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;700;800&display=swap');
.stApp {background:#F6F7F2;}
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp button {font-family:'Plus Jakarta Sans',sans-serif;}
.stApp, .stApp p, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp label {color:#1F2A24;}
.stApp a {color:#1E4D3B; font-weight:700;}
.block-container {max-width:520px; padding-top:1rem;}
header[data-testid="stHeader"] {background:transparent;}

div.stButton > button {background:#1E4D3B; color:#fff; border:0; border-radius:999px;
    font-weight:700; padding:0.7rem 1.5rem; box-shadow:0 6px 18px rgba(30,77,59,.18);}
div.stButton > button p {color:#fff;}
div.stButton > button:hover {background:#17392C; color:#fff;}

div[data-baseweb="tab-list"] {background:#EAEEE3; border-radius:999px; padding:4px; gap:4px;}
button[data-baseweb="tab"] {border-radius:999px; height:auto; padding:8px 14px; flex:1;}
button[data-baseweb="tab"][aria-selected="true"] {background:#1E4D3B;}
button[data-baseweb="tab"][aria-selected="true"] p {color:#fff;}
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] {display:none;}

div[data-testid="stVerticalBlockBorderWrapper"] {background:#fff; border-radius:20px;}

div[role="radiogroup"] {gap:8px;}
div[role="radiogroup"] label {background:#fff; border:1.5px solid #D5DBCD; border-radius:999px; padding:8px 18px; margin-right:0;}
label[data-baseweb="radio"] > div:first-child {display:none;}
div[role="radiogroup"] label:has(input:checked) {background:#1E4D3B; border-color:#1E4D3B;}
div[role="radiogroup"] label:has(input:checked) p {color:#fff;}

[data-testid="stFileUploaderDropzone"] {background:#fff; border:2px dashed #C9D3BF; border-radius:20px; padding:24px;}
[data-testid="stFileUploaderDropzone"] button {background:#1E4D3B; color:#fff; border:0; border-radius:999px; font-weight:700;}
[data-testid="stCameraInput"] > div {border-radius:20px; overflow:hidden;}
[data-testid="stCameraInput"] button {background:#1E4D3B; color:#fff; border:0; border-radius:999px; font-weight:700;}
[data-testid="stImage"] img {border-radius:16px;}

[data-testid="stExpander"] {background:#fff; border:1px solid #E3E7DC; border-radius:16px; box-shadow:none;}
[data-testid="stExpander"] summary {font-weight:700;}

.hook-row {display:flex; justify-content:space-between; align-items:center; background:#E4ECE0;
    border-radius:14px; padding:12px 16px; margin:4px 0 12px; font-size:14px;}
.hook-row span {color:#1E4D3B; font-weight:800;}
</style>
"""


# ---------------------------------------------------------------- floating crochet decorations

def install_floating_decor():
    """Add subtle, lightweight crochet-themed decorations behind the app content."""
    components.html("""
    <script>
    (function () {
      const doc = window.parent.document;
      if (doc.getElementById('crochet-floating-decor')) return;

      const app = doc.querySelector('.stApp');
      if (!app) return;

      const layer = doc.createElement('div');
      layer.id = 'crochet-floating-decor';
      layer.innerHTML = `
        <span class="crochet-float yarn yarn-one">
          <svg viewBox="0 0 80 80" aria-hidden="true">
            <circle cx="40" cy="40" r="29" fill="#D9A6A0"/>
            <path d="M14 34c16 9 36 9 52-2M12 45c18 8 39 7 56-3M25 15c8 17 11 35 6 51M48 13c-8 17-11 37-5 54" fill="none" stroke="#A96F72" stroke-width="3.2" stroke-linecap="round"/>
          </svg>
        </span>
        <span class="crochet-float flower flower-one">
          <svg viewBox="0 0 80 80" aria-hidden="true">
            <g fill="#E8B9C8"><ellipse cx="40" cy="19" rx="10" ry="15"/><ellipse cx="40" cy="61" rx="10" ry="15"/><ellipse cx="19" cy="40" rx="15" ry="10"/><ellipse cx="61" cy="40" rx="15" ry="10"/><ellipse cx="25" cy="25" rx="10" ry="14" transform="rotate(-45 25 25)"/><ellipse cx="55" cy="25" rx="10" ry="14" transform="rotate(45 55 25)"/><ellipse cx="25" cy="55" rx="10" ry="14" transform="rotate(45 25 55)"/><ellipse cx="55" cy="55" rx="10" ry="14" transform="rotate(-45 55 55)"/></g>
            <circle cx="40" cy="40" r="10" fill="#E9C77B"/>
            <path d="M35 37q5-5 10 0M35 43q5 5 10 0" fill="none" stroke="#B58B4C" stroke-width="1.8" stroke-linecap="round"/>
          </svg>
        </span>
        <span class="crochet-float bear bear-one">
          <svg viewBox="0 0 90 90" aria-hidden="true">
            <g fill="#C99B78" stroke="#A8795D" stroke-width="2.2">
              <circle cx="25" cy="25" r="13"/><circle cx="65" cy="25" r="13"/><circle cx="45" cy="46" r="30"/>
            </g>
            <g fill="none" stroke="#E8C6A8" stroke-width="2" opacity=".8">
              <path d="M24 22q7 5 13 0M51 22q7 5 13 0M22 42q10 6 18 0M50 42q10 6 18 0M28 57q17 9 34 0"/>
            </g>
            <ellipse cx="45" cy="55" rx="15" ry="11" fill="#F0D8C1"/>
            <circle cx="35" cy="43" r="2.7" fill="#49352D"/><circle cx="55" cy="43" r="2.7" fill="#49352D"/>
            <path d="M42 53q3-3 6 0q-3 5-6 0" fill="#8C5D4B"/>
          </svg>
        </span>
        <span class="crochet-float heart heart-one">♡</span>
        <span class="crochet-float yarn yarn-two">
          <svg viewBox="0 0 80 80" aria-hidden="true">
            <circle cx="40" cy="40" r="29" fill="#AFC5A3"/>
            <path d="M14 34c16 9 36 9 52-2M12 45c18 8 39 7 56-3M25 15c8 17 11 35 6 51M48 13c-8 17-11 37-5 54" fill="none" stroke="#6E8F72" stroke-width="3.2" stroke-linecap="round"/>
          </svg>
        </span>
        <span class="crochet-float flower flower-two">
          <svg viewBox="0 0 80 80" aria-hidden="true">
            <g fill="#E7C98B"><ellipse cx="40" cy="19" rx="9" ry="14"/><ellipse cx="40" cy="61" rx="9" ry="14"/><ellipse cx="19" cy="40" rx="14" ry="9"/><ellipse cx="61" cy="40" rx="14" ry="9"/><ellipse cx="25" cy="25" rx="9" ry="13" transform="rotate(-45 25 25)"/><ellipse cx="55" cy="25" rx="9" ry="13" transform="rotate(45 55 25)"/><ellipse cx="25" cy="55" rx="9" ry="13" transform="rotate(45 25 55)"/><ellipse cx="55" cy="55" rx="9" ry="13" transform="rotate(-45 55 55)"/></g>
            <circle cx="40" cy="40" r="10" fill="#C77B5A"/>
          </svg>
        </span>
      `;

      const style = doc.createElement('style');
      style.id = 'crochet-floating-style';
      style.textContent = `
        #crochet-floating-decor {
          position: fixed; inset: 0; overflow: hidden; pointer-events: none;
          z-index: 0; contain: layout paint;
        }
        #crochet-floating-decor .crochet-float {
          position: absolute; display: block; opacity: .42;
          animation: crochet-drift 9s ease-in-out infinite;
          filter: drop-shadow(0 4px 7px rgba(65, 65, 45, .08));
        }
        #crochet-floating-decor svg { width: 100%; height: 100%; display: block; }
        #crochet-floating-decor .yarn { width: 58px; height: 58px; }
        #crochet-floating-decor .yarn-one { top: 16%; left: 3%; animation-delay: -2s; }
        #crochet-floating-decor .yarn-two { right: 4%; bottom: 15%; width: 48px; height: 48px; animation-delay: -6s; }
        #crochet-floating-decor .flower { width: 48px; height: 48px; }
        #crochet-floating-decor .flower-one { top: 38%; right: 3%; animation-delay: -4s; }
        #crochet-floating-decor .flower-two { bottom: 25%; left: 5%; width: 38px; height: 38px; animation-delay: -1s; }
        #crochet-floating-decor .bear { width: 66px; height: 66px; }
        #crochet-floating-decor .bear-one { top: 70%; right: 7%; animation-delay: -5s; }
        #crochet-floating-decor .heart { top: 12%; right: 17%; color: #C77B8A; font: 42px Georgia, serif; animation-delay: -3s; }
        @keyframes crochet-drift {
          0%, 100% { transform: translate3d(0, 0, 0) rotate(-7deg); }
          50% { transform: translate3d(7px, -18px, 0) rotate(8deg); }
        }
        @media (max-width: 640px) {
          #crochet-floating-decor .yarn { width: 40px; height: 40px; }
          #crochet-floating-decor .flower { width: 34px; height: 34px; }
          #crochet-floating-decor .bear { width: 48px; height: 48px; }
          #crochet-floating-decor .heart { font-size: 30px; }
          #crochet-floating-decor .yarn-one { left: 1%; top: 20%; }
          #crochet-floating-decor .flower-one { right: 1%; top: 45%; }
          #crochet-floating-decor .bear-one { right: 2%; }
        }
        @media (prefers-reduced-motion: reduce) {
          #crochet-floating-decor .crochet-float { animation: none; }
        }
        .stApp .block-container { position: relative; z-index: 1; }
      `;
      doc.head.appendChild(style);
      app.prepend(layer);
    })();
    </script>
    """, height=0)


# ---------------------------------------------------------------- themes

THEMES = {
    "Sage & Forest": {
        "#1E4D3B": "#1E4D3B", "#17392C": "#17392C",
        "#F6F7F2": "#F6F7F2", "#EAEEE3": "#EAEEE3",
        "#1F2A24": "#1F2A24", "#5F6B63": "#5F6B63",
        "#D5DBCD": "#D5DBCD", "#E3E7DC": "#E3E7DC",
        "#EEF2E8": "#EEF2E8", "#E4ECE0": "#E4ECE0",
        "#C9D3BF": "#C9D3BF", "#E9F0E4": "#E9F0E4",
        "#9DB58F": "#9DB58F", "#C77B5A": "#C77B5A",
        "#6E8F72": "#6E8F72",
    },
    "Terracotta": {
        "#1E4D3B": "#A64F3C", "#17392C": "#853D30",
        "#F6F7F2": "#FBF3EF", "#EAEEE3": "#F4DED5",
        "#1F2A24": "#392720", "#5F6B63": "#80665D",
        "#D5DBCD": "#E7C8BC", "#E3E7DC": "#EBD8D0",
        "#EEF2E8": "#F8E8E0", "#E4ECE0": "#F1D9CE",
        "#C9D3BF": "#DDB8A8", "#E9F0E4": "#F5E4DA",
        "#9DB58F": "#A7AD8A", "#C77B5A": "#C87955",
        "#6E8F72": "#9B755F",
    },
    "Berry Rose": {
        "#1E4D3B": "#8A3F67", "#17392C": "#6F3152",
        "#F6F7F2": "#FFF6F8", "#EAEEE3": "#F4E2E9",
        "#1F2A24": "#35242E", "#5F6B63": "#806B75",
        "#D5DBCD": "#E8C9D5", "#E3E7DC": "#EEDAE2",
        "#EEF2E8": "#F9EAF0", "#E4ECE0": "#F2DDE6",
        "#C9D3BF": "#DEB8C9", "#E9F0E4": "#F7E8EE",
        "#9DB58F": "#9AB3A0", "#C77B5A": "#C7838D",
        "#6E8F72": "#92718A",
    },
    "Coastal Teal": {
        "#1E4D3B": "#00666A", "#17392C": "#004F53",
        "#F6F7F2": "#F2F8F8", "#EAEEE3": "#DCEEEF",
        "#1F2A24": "#1D3032", "#5F6B63": "#607477",
        "#D5DBCD": "#C6DCDD", "#E3E7DC": "#D9E7E8",
        "#EEF2E8": "#E8F3F4", "#E4ECE0": "#DDEDEF",
        "#C9D3BF": "#B8D2D4", "#E9F0E4": "#E0EEEE",
        "#9DB58F": "#78B6B4", "#C77B5A": "#D6A78D",
        "#6E8F72": "#4D9295",
    },
}


def apply_theme(content, theme_name):
    """Apply a palette in one pass so new colors are not replaced again."""
    import re

    colors = THEMES[theme_name]
    pattern = re.compile(
        "|".join(re.escape(c) for c in sorted(colors, key=len, reverse=True)),
        re.IGNORECASE,
    )
    return pattern.sub(lambda m: colors[m.group(0).upper()], content)



def photo(key):
    """Show your own photo if stitch_photos/<key>.jpg exists next to this file."""
    for ext in ('jpg', 'jpeg', 'png', 'webp'):
        p = os.path.join(HERE, 'stitch_photos', f'{key}.{ext}')
        if os.path.exists(p):
            im = Image.open(p).convert('RGB')
            im.thumbnail((160, 160))
            buf = io.BytesIO()
            im.save(buf, 'JPEG', quality=80)
            data = base64.b64encode(buf.getvalue()).decode()
            return (f'<img src="data:image/jpeg;base64,{data}" alt="{key}" '
                    'style="width:72px;height:72px;object-fit:cover;border-radius:14px">')
    return ''


def sym(inner):
    return ('<svg width="34" height="34" viewBox="0 0 40 40" fill="none" stroke="#1E4D3B" '
            'stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            + inner + '</svg>')


# YouTube Short IDs. Leave '' for no video (the tools are photos only).
VIDEOS = {
    'chain': '7v-mssy5rKU',
    'slip': 'y70CjT8XXnY',
    'sc': 'xl-HOQFfhWI',
    'hdc': '6IkAhQYJXec',
    'dc': 'kIM2iQi14Z0',
    'magic': 'F4eQO8RnAIY',
    'hook': '', 'darning': '', 'scissors': '', 'markers': '', 'counter': '',
}


def row(icon_svg, title, desc, key):
    vid = VIDEOS.get(key, '')
    watch = ''
    if vid:
        watch = (f'<details data-v="{vid}" style="margin-top:6px">'
                 '<summary style="cursor:pointer;color:#1E4D3B;font-weight:700;font-size:14px">&#9654; Watch video</summary></details>'
                 '<script>(function(){var d=document.currentScript.previousElementSibling;'
                 'd.addEventListener("toggle",function(){if(d.open&&!d.querySelector("iframe")){'
                 'var f=document.createElement("iframe");f.src="https://www.youtube.com/embed/"+d.dataset.v;'
                 'f.style.cssText="width:200px;height:356px;border:0;border-radius:12px;margin-top:8px;display:block";'
                 'f.allow="autoplay; encrypted-media; picture-in-picture";'
                 'f.referrerPolicy="strict-origin-when-cross-origin";'
                 'f.allowFullscreen=true;d.appendChild(f);}});})();</script>')
    return ('<div style="display:flex;align-items:flex-start;gap:12px;padding:12px;margin-bottom:10px;'
            'background:#fff;border:1px solid #E3E7DC;border-radius:16px">'
            '<div style="flex:none;width:44px;height:44px;border-radius:12px;background:#EEF2E8;'
            f'display:flex;align-items:center;justify-content:center">{icon_svg}</div>'
            f'<div style="flex:1"><b>{tr(title)}</b>'
            f'<div style="font-size:14px;color:#5F6B63;margin-top:2px">{tr(desc)}</div>{watch}</div>'
            f'{photo(key)}</div>')


STITCHES = [
    (sym('<ellipse cx="20" cy="20" rx="12" ry="7"/>'), "Chain (ch)", "The base of every project", "chain"),
    (sym('<circle cx="20" cy="20" r="4.5" fill="#1E4D3B"/>'), "Slip stitch (sl st)", "Joins rounds and finishes the edge", "slip"),
    (sym('<path d="M20 8v24M8 20h24"/>'), "Single crochet (sc)", "The easiest stitch, tight and dense", "sc"),
    (sym('<path d="M10 9h20M20 9v24"/>'), "Half double crochet (hdc)", "Between single and double crochet", "hdc"),
    (sym('<path d="M10 9h20M20 9v24M14 18l12-5"/>'), "Double crochet (dc)", "Taller stitch, works up fast", "dc"),
    (sym('<circle cx="20" cy="20" r="10"/><path d="M26 27c3 4 7 5 9 5"/>'), "Magic ring", "Starts round pieces like plushies", "magic"),
]

TOOLS = [
    (sym('<path d="M8 32L28 12" stroke-width="4"/><path d="M28 12l3-3c1.5-1.5 4 0 3 1.8-.8 1.3-2.6 1-3 .2"/>'), "Crochet hook", "The size is on your yarn label", "hook"),
    (sym('<path d="M6 34L33 7"/><ellipse cx="33" cy="7" rx="2" ry="4.5" transform="rotate(45 33 7)"/>'), "Darning needle", "Also called a yarn needle, for weaving in ends", "darning"),
    (sym('<circle cx="12" cy="30" r="4"/><circle cx="28" cy="30" r="4"/><path d="M15 27L30 8M25 27L10 8"/>'), "Scissors", "Small and sharp", "scissors"),
    (sym('<circle cx="20" cy="22" r="9"/><path d="M20 13v-5"/>'), "Stitch markers", "Mark the start of a round", "markers"),
    (sym('<rect x="8" y="10" width="24" height="20" rx="4"/><text x="20" y="25" text-anchor="middle" font-size="12" fill="#1E4D3B" stroke="none">12</text>'), "Row counter", "Keeps track of your rows", "counter"),
]

PLAYLIST = "PLLpVur4DPg1jlHpxaXYxXMDJK3AUCbwL_"


# ---------------------------------------------------------------- sound

def play_sound(kind):
    notes = {'click': [[660, 0.08]],
             'done': [[523, 0.12], [659, 0.12], [784, 0.25]]}[kind]
    components.html(f"""
<script>
try {{
  const AC = window.parent.AudioContext || window.parent.webkitAudioContext;
  const ctx = new AC();
  let t = ctx.currentTime;
  for (const [f, d] of {notes}) {{
    const o = ctx.createOscillator(); const g = ctx.createGain();
    o.frequency.value = f; o.connect(g); g.connect(ctx.destination);
    g.gain.setValueAtTime(0.5, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + d);
    o.start(t); o.stop(t + d); t += d;
  }}
}} catch (e) {{}}
</script>""", height=0)


# ---------------------------------------------------------------- pages

st.session_state.setdefault('entered', False)
st.session_state.setdefault('theme', 'Sage & Forest')
st.session_state.setdefault('language', 'English')

lang_col, theme_col = st.columns(2)
with lang_col:
    language_name = st.selectbox(
        "🌐 " + tr("Choose your language"),
        list(LANGUAGES.keys()),
        key="language",
    )
st.session_state.language_code = LANGUAGES[language_name]
with theme_col:
    theme_name = st.selectbox(
        "🎨 " + tr("Choose your theme"),
        list(THEMES.keys()),
        key="theme",
    )

if st.session_state.language_code == 'ar':
    st.markdown("""<style>
    @import url('https://fonts.googleapis.com/css2?family=Noto+Naskh+Arabic:wght@400;500;600;700&display=swap');
    .stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3,
    .stApp button, .stApp input, .stApp textarea, .stApp [data-baseweb] {
      font-family:'Noto Naskh Arabic','Arial',sans-serif !important;
    }
    .stApp .block-container {direction:rtl; text-align:right;}
    .stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stCaptionContainer"] {direction:rtl;text-align:right;}
    .stApp [data-testid="stFileUploaderDropzone"] {direction:rtl;}
    </style>""", unsafe_allow_html=True)

st.markdown(
    apply_theme(PAGE_CSS, theme_name),
    unsafe_allow_html=True,
)

install_floating_decor()

sound = st.session_state.pop('sound', None)
if sound:
    play_sound(sound)

components.html("""
<script>
(function () {
  const w = window.parent;
  if (w.__crochetClick) return;
  w.__crochetClick = true;
  const AC = w.AudioContext || w.webkitAudioContext;
  let ctx;
  w.document.addEventListener('click', function (e) {
    if (!e.target.closest('[role="tab"], [data-testid="stExpander"] summary, div[role="radiogroup"] label')) return;
    try {
      ctx = ctx || new AC();
      const o = ctx.createOscillator();
      const g = ctx.createGain();
      o.frequency.value = 600;
      o.connect(g);
      g.connect(ctx.destination);
      const t = ctx.currentTime;
      g.gain.setValueAtTime(0.5, t);
      g.gain.exponentialRampToValueAtTime(0.001, t + 0.08);
      o.start(t);
      o.stop(t + 0.08);
    } catch (err) {}
  }, true);
})();
</script>
""", height=0)


def show_result(d):
    st.markdown(f"### {d['title']}  ({d['conf'] * 100:.0f}% sure)")
    st.markdown(f'<div class="hook-row"><b>{tr("Hook size")}</b><span>{d["hook"]}</span></div>',
                unsafe_allow_html=True)
    st.markdown(f"**{tr('Best uses')}:** {d['uses']}")

    with st.expander(tr("Tips"), expanded=True):
        st.markdown(f"**{tr('Tip')}:** {d['tip']}")
        st.markdown(f"**{tr('Common mistake')}:** {d['mistake']}")
        st.markdown(f"**{tr('Best stitches')}:** {d['stitches']}")
        st.markdown(f"**{tr('Difficulty')}:** {d['difficulty']}")

    with st.expander(tr("Patterns"), expanded=True):
        if d['patterns']:
            st.markdown("\n".join(d['patterns']))
        else:
            st.write(tr("No pattern added yet."))

    with st.expander(tr("Tunisian")):
        st.markdown(f"**{tr('Suitability')}:** {d['tun_suit']}")
        if d['tun_suit'] != 'rarely':
            st.markdown(f"**{tr('Best uses')}:** {d['tun_uses']}")
            st.markdown(f"**{tr('Stitches')}:** {d['tun_stitches']}")
        st.markdown(f"**Tip:** {d['tun_tip']}")
        if d['tun_links']:
            st.markdown("\n".join(d['tun_links']))

    with st.expander(tr("Care")):
        st.markdown(f"**{tr('Care')}:** {d['care']}")
        st.markdown(f"**{tr('Yardage')}:** {d['yardage']}")
        st.markdown(f"**{tr('Substitute')}:** {d['substitute']}")


WORK_PAGE = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;700;800&display=swap');
body{margin:0;font-family:'Plus Jakarta Sans',sans-serif;color:#1F2A24;background:transparent}
h3{margin:0 0 4px;color:#1F2A24;font-size:18px}
p.s{margin:0 0 12px;font-size:13px;color:#5F6B63}
.btn{display:inline-block;background:#1E4D3B;color:#fff;border:1.5px solid #1E4D3B;border-radius:999px;font-weight:700;padding:10px 18px;margin:0 6px 8px 0;cursor:pointer;font-size:14px}
.btn.alt{background:#fff;color:#1E4D3B}
input[type=text]{width:100%;box-sizing:border-box;padding:10px 12px;border:1.5px solid #D5DBCD;border-radius:14px;font-size:15px;margin-bottom:10px;background:#fff;font-family:inherit}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:8px}
.card{background:#fff;border:1px solid #E3E7DC;border-radius:16px;overflow:hidden;padding-bottom:4px}
.card img{width:100%;height:140px;object-fit:cover;display:block}
.card .t{padding:8px 10px;font-size:13px;color:#5F6B63}
.card .t b{display:block;color:#1F2A24;font-size:14px}
.card a,.card button{font-size:13px;color:#1E4D3B;font-weight:700;background:none;border:0;padding:4px 10px;cursor:pointer;text-decoration:none;font-family:inherit}
.msg{font-size:13px;margin-top:8px;color:#5F6B63}
</style>
<div class="box">
<h3>My crochet work</h3>
<p class="s">Photos are saved only on this phone. Nobody else can see them.</p>
<input type="text" id="name" placeholder="Name your project (optional)" maxlength="40">
<label class="btn" for="cam">Take a photo</label>
<label class="btn alt" for="gal">Add from gallery</label>
<input id="cam" type="file" accept="image/*" capture="environment" hidden>
<input id="gal" type="file" accept="image/*" hidden>
<div class="msg" id="msg"></div>
<div class="grid" id="grid"></div>
</div>
<script>
var DB='crochet-archive', ST='works';
var msg=document.getElementById('msg'), grid=document.getElementById('grid');
function openDb(){return new Promise(function(res,rej){var r=indexedDB.open(DB,1);
  r.onupgradeneeded=function(){r.result.createObjectStore(ST,{keyPath:'id'});};
  r.onsuccess=function(){res(r.result);};r.onerror=function(){rej(r.error);};});}
function tx(mode,fn){return openDb().then(function(db){return new Promise(function(res,rej){
  var t=db.transaction(ST,mode);var out=fn(t.objectStore(ST));
  t.oncomplete=function(){res(out&&out.result);};t.onerror=function(){rej(t.error);};});});}
function getAll(){return tx('readonly',function(s){return s.getAll();});}
function put(it){return tx('readwrite',function(s){return s.put(it);});}
function remove(id){return tx('readwrite',function(s){return s.delete(id);});}
function shrink(file){return new Promise(function(res,rej){
  var url=URL.createObjectURL(file),img=new Image();
  img.onload=function(){var k=Math.min(1,1000/Math.max(img.width,img.height));
    var c=document.createElement('canvas');c.width=Math.round(img.width*k);c.height=Math.round(img.height*k);
    c.getContext('2d').drawImage(img,0,0,c.width,c.height);URL.revokeObjectURL(url);
    res(c.toDataURL('image/jpeg',0.8));};
  img.onerror=function(){rej(new Error('bad image'));};img.src=url;});}
function render(){getAll().then(function(items){
  items.sort(function(a,b){return b.id-a.id;});
  grid.innerHTML='';
  if(!items.length){msg.textContent='Nothing saved yet. Take your first photo!';return;}
  msg.textContent=items.length+' saved';
  items.forEach(function(it){
    var card=document.createElement('div');card.className='card';
    var im=document.createElement('img');im.src=it.data;card.appendChild(im);
    var t=document.createElement('div');t.className='t';
    var b=document.createElement('b');b.textContent=it.name||'My project';
    var d=document.createElement('span');d.textContent=new Date(it.id).toLocaleDateString();
    t.appendChild(b);t.appendChild(d);card.appendChild(t);
    var a=document.createElement('a');a.textContent='Download';a.href=it.data;a.download=(it.name||'crochet')+'.jpg';
    var x=document.createElement('button');x.textContent='Delete';
    x.onclick=function(){if(confirm('Delete this photo?')){remove(it.id).then(render);}};
    card.appendChild(a);card.appendChild(x);grid.appendChild(card);
  });
}).catch(function(){msg.textContent='Saving is not available in this browser.';});}
function add(file){if(!file)return;msg.textContent='Saving...';
  shrink(file).then(function(data){
    return put({id:Date.now(),name:document.getElementById('name').value.trim(),data:data});})
  .then(function(){document.getElementById('name').value='';render();})
  .catch(function(){msg.textContent='Could not save this photo.';});}
['cam','gal'].forEach(function(id){var el=document.getElementById(id);
  el.onchange=function(){add(el.files[0]);el.value='';};});
render();
</script>
"""


def localized_work_page():
    page = WORK_PAGE
    phrases = [
        "My crochet work", "Photos are saved only on this phone. Nobody else can see them.",
        "Name your project (optional)", "Take a photo", "Add from gallery",
        "Nothing saved yet. Take your first photo!", "Download", "Delete",
        "Delete this photo?", "Saving...", "Could not save this photo.",
        "Saving is not available in this browser.",
    ]
    for phrase in phrases:
        page = page.replace(phrase, tr(phrase))
    code = st.session_state.get("language_code", "en")
    direction = "rtl" if code == "ar" else "ltr"
    page = page.replace('<div class="box">', f'<div class="box" dir="{direction}">')
    page = page.replace("body{margin:0;", f"body{{direction:{direction};margin:0;")
    return page


def rows_box(items):
    code = st.session_state.get("language_code", "en")
    direction = "rtl" if code == "ar" else "ltr"
    font = "'Noto Naskh Arabic',Arial,sans-serif" if code == "ar" else "'Plus Jakarta Sans',sans-serif"
    return ('<style>' + FONT + '</style>'
            f'<div dir="{direction}" style="font-family:{font};color:#1F2A24;padding:2px">'
            + ''.join(row(*i) for i in items) + '</div>')


if not st.session_state.entered:
    components.html(apply_theme(hero_page(), theme_name), height=470)
    left, mid, right = st.columns([1, 2, 1])
    with mid:
        if st.button(tr("Your crochet assistant"), use_container_width=True):
            st.session_state.sound = 'click'
            st.session_state.entered = True
            st.rerun()
else:
    st.markdown(apply_theme(banner(), theme_name), unsafe_allow_html=True)
    tab_helper, tab_start, tab_work = st.tabs([tr("Yarn Helper"), tr("Start here"), tr("My work")])

    with tab_helper:
        st.markdown(tr("1. Choose how to add your yarn. 2. Add a clear photo. 3. Read the result below."))
        source = st.radio(tr("How do you want to add your yarn?"),
                          [tr("Take a photo"), tr("Upload a photo")] , horizontal=True)
        if source == tr("Take a photo"):
            chosen = st.camera_input(tr("Take a photo of your yarn"))
        else:
            chosen = st.file_uploader(tr("Choose a photo from your gallery"),
                                      type=["jpg", "jpeg", "png", "webp"])
        st.caption(tr("Tip: good light and a close-up of the yarn work best."))

        with st.container(border=True):
            if chosen is None:
                st.write(tr("Your result will appear here after you add a photo."))
            else:
                pil = Image.open(chosen)
                if source == tr("Upload a photo"):
                    st.image(pil)
                with st.spinner(tr("Looking at your yarn...")):
                    message, data = predict(pil)
                if data is None:
                    st.warning(message)
                else:
                    show_result(data)
                    key = (chosen.name, chosen.size)
                    if st.session_state.get('last_done') != key:
                        st.session_state.last_done = key
                        play_sound('done')

    with tab_start:
        watch, stitches, tools = st.tabs([tr("Watch"), tr("Stitches"), tr("Tools")])
        with watch:
            st.markdown(tr("Watch these in order, they start from the very basics."))
            components.iframe(f"https://www.youtube.com/embed/videoseries?list={PLAYLIST}", height=300)
            st.markdown(f"[Open the playlist on YouTube](https://youtube.com/playlist?list={PLAYLIST})")
        with stitches:
            components.html(apply_theme(rows_box(STITCHES), theme_name), height=600, scrolling=True)
        with tools:
            components.html(apply_theme(rows_box(TOOLS), theme_name), height=120 * len(TOOLS) + 30)

    with tab_work:
        components.html(apply_theme(localized_work_page(), theme_name), height=720, scrolling=True)

    if st.button(tr("Back to welcome")):
        st.session_state.sound = 'click'
        st.session_state.entered = False
        st.rerun()
