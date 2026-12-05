"""Build the ShareChat RecSys finale deck (native, editable PowerPoint charts and tables).

Run from the repository root:
    uv run --no-project --with python-pptx python final_s025/deck/build_deck.py
"""
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_MARKER_STYLE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.dml import MSO_LINE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

OUT = Path(__file__).resolve().parent / 'ShareChat_RecSys_Finale.pptx'

NAVY = RGBColor(0x1B, 0x2A, 0x41)
ORANGE = RGBColor(0xF2, 0x6B, 0x2A)
TEAL = RGBColor(0x2A, 0x9D, 0x8F)
GREY = RGBColor(0x5F, 0x6B, 0x7A)
LIGHT = RGBColor(0xF3, 0xF5, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RED = RGBColor(0xC0, 0x39, 0x2B)
FONT = 'Arial'

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
page = {'n': 0}


def text(slide, s, left, top, width, height, size=18, bold=False, color=NAVY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    lines = s if isinstance(s, list) else [s]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = line
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
    return box


def bullets(slide, items, left, top, width, height, size=18, gap=8):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        level, s = item if isinstance(item, tuple) else (0, item)
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        r = p.add_run()
        r.text = ('•  ' if level == 0 else '–  ') + s
        r.font.name = FONT
        r.font.size = Pt(size - 2 * level)
        r.font.color.rgb = NAVY if level == 0 else GREY
        p.level = level
    return box


def card(slide, left, top, width, height, big, small, fill=LIGHT, big_color=ORANGE, big_size=32, small_size=14):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.adjustments[0] = 0.08
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.fill.background()
    shape.shadow.inherit = False
    text(slide, big, left + 0.15, top + 0.15, width - 0.3, height * 0.5, size=big_size, bold=True, color=big_color, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(slide, small.split('\n'), left + 0.15, top + height * 0.52, width - 0.3, height * 0.45, size=small_size, color=NAVY, align=PP_ALIGN.CENTER)
    return shape


def box(slide, left, top, width, height, label, fill=NAVY, color=WHITE, size=14, bold=True):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.adjustments[0] = 0.1
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.fill.background()
    shape.shadow.inherit = False
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    lines = label if isinstance(label, list) else [label]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = line
        r.font.name = FONT
        r.font.size = Pt(size if i == 0 else size - 3)
        r.font.bold = bold and i == 0
        r.font.color.rgb = color
    return shape


def arrow(slide, left, top, width, height, color=GREY):
    a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(left), Inches(top), Inches(width), Inches(height))
    a.fill.solid()
    a.fill.fore_color.rgb = color
    a.line.fill.background()
    a.shadow.inherit = False


def table(slide, rows, left, top, width, col_widths, size=13, row_h=0.42, highlight=None, header_fill=NAVY):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(left), Inches(top), Inches(width), Inches(row_h * len(rows)))
    tbl = shape.table
    for j, w in enumerate(col_widths):
        tbl.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT
            r.font.size = Pt(size)
            cell.fill.solid()
            if i == 0:
                cell.fill.fore_color.rgb = header_fill
                r.font.bold = True
                r.font.color.rgb = WHITE
            elif highlight is not None and i == highlight:
                cell.fill.fore_color.rgb = RGBColor(0xFD, 0xE8, 0xDC)
                r.font.bold = True
                r.font.color.rgb = NAVY
            else:
                cell.fill.fore_color.rgb = WHITE if i % 2 else LIGHT
                r.font.color.rgb = NAVY
    return tbl


def new_slide(title, kicker=None, notes=''):
    page['n'] += 1
    slide = prs.slides.add_slide(BLANK)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.18), prs.slide_height)
    bar.fill.solid(); bar.fill.fore_color.rgb = ORANGE; bar.line.fill.background(); bar.shadow.inherit = False
    if kicker:
        text(slide, kicker.upper(), 0.6, 0.35, 12, 0.35, size=12, bold=True, color=ORANGE)
    text(slide, title, 0.6, 0.62, 12.2, 0.8, size=30, bold=True, color=NAVY)
    text(slide, 'ShareChat RecSys Challenge 2026 · Team dheerajgattupalli', 0.6, 7.0, 8, 0.3, size=11, color=GREY)
    if notes:
        slide.notes_slide.notes_text_frame.text = notes
    return slide


def style_chart(chart, legend=True, size=12):
    chart.font.name = FONT
    chart.font.size = Pt(size)
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.BOTTOM
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(size)


# 1. Title -------------------------------------------------------------------
page['n'] += 1
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background(); bg.shadow.inherit = False
stripe = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, Inches(5.1), prs.slide_width, Inches(0.08))
stripe.fill.solid(); stripe.fill.fore_color.rgb = ORANGE; stripe.line.fill.background(); stripe.shadow.inherit = False
text(s, 'SHARECHAT RECSYS CHALLENGE 2026 · FINALIST PRESENTATION', 0.8, 1.2, 11.5, 0.4, size=14, bold=True, color=ORANGE)
text(s, 'Predicting Watches One Row at a Time', 0.8, 1.8, 11.5, 1.2, size=44, bold=True, color=WHITE)
text(s, 'How a validation process I trusted improved my score at every step, without request context', 0.8, 3.0, 11.5, 0.9, size=20, color=RGBColor(0xC9, 0xD3, 0xE0))
text(s, '0.83747 private ROC AUC  ·  strictly row-independent  ·  fully reproducible', 0.8, 4.2, 11.5, 0.6, size=20, bold=True, color=WHITE)
text(s, 'Dheeraj Gattupalli   |   Team dheerajgattupalli   |   ShareChat HQ, Bangalore   |   5 December 2026', 0.8, 5.5, 11.5, 0.5, size=16, color=RGBColor(0xC9, 0xD3, 0xE0))
s.notes_slide.notes_text_frame.text = (
    "Thank you for having me. In the next 30 minutes I'll walk through how I predicted watches for each impression "
    "using only the information in that single row, and why a disciplined validation process mattered more than any single model.")

# 2. Hook --------------------------------------------------------------------
s = new_slide('I had 0.886. Then I deleted it.', '1 · Approach', notes=(
    "My first row-only baseline, S001 CatBoost, scored 0.809 private. Then, like many teams, I added request context: how many videos were in the same request "
    "and how each ranked against the others. That got me to 0.886 public. When the hosts clarified that the serving model must not use request_id or request grouping, "
    "I deleted those features and went back to the row-only path from S001. Seven row-only submissions later, S025 reached 0.837 private. Everything in this talk is about that climb."))
# Left: row-only start. Top: request-context detour (deleted). Bottom: row-only climb to the final score.
card(s, 0.7, 2.55, 2.9, 2.1, '0.80888', 'S001 · first row-only\nbaseline (CatBoost)', big_color=GREY, big_size=30)
card(s, 5.1, 1.45, 3.1, 1.75, '0.88648', 'Request context (public)\ndeleted', big_color=RED, big_size=28)
up = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(3.65), Inches(2.9), Inches(5.05), Inches(2.3))
up.line.color.rgb = GREY; up.line.width = Pt(3); up.line.dash_style = MSO_LINE.DASH
text(s, 'tried request features', 3.3, 2.05, 2.0, 0.4, size=11, bold=True, color=GREY, align=PP_ALIGN.CENTER)
back = s.shapes.add_shape(MSO_SHAPE.LEFT_ARROW, Inches(3.75), Inches(3.3), Inches(4.4), Inches(0.38))
back.fill.solid(); back.fill.fore_color.rgb = RED; back.line.fill.background(); back.shadow.inherit = False
text(s, 'host clarification: back to S001, row-only', 4.0, 3.68, 4.2, 0.35, size=11, bold=True, color=RED, align=PP_ALIGN.CENTER)
climb = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(3.75), Inches(4.25), Inches(6.1), Inches(0.55))
climb.fill.solid(); climb.fill.fore_color.rgb = ORANGE; climb.line.fill.background(); climb.shadow.inherit = False
text(s, 'row-only climb, 7 steps (S002 to S025): +0.0286 private, up at every step', 3.65, 4.8, 6.3, 0.4,
     size=12, bold=True, color=ORANGE, align=PP_ALIGN.CENTER)
card(s, 10.0, 2.55, 2.9, 2.1, '0.83747', 'S025 · final\n(private, row-only)', big_color=ORANGE, big_size=30)
bullets(s, [
    'Host clarification: the model predicting the test set must not use request_id or request grouping.',
    'That matches real serving: each impression is scored on its own.',
], 0.7, 5.45, 12.2, 1.3, size=16, gap=6)

# 3. Problem -----------------------------------------------------------------
s = new_slide('The task: will this user watch this video?', '1 · Approach', notes=(
    "1.54 million labeled impressions over 72 hours; the task is to score the next 78 hours. Only about 5% are watched, the metric is one global ROC AUC, "
    "and every feature is masked, so I had to infer what columns mean from how they behave."))
card(s, 0.8, 1.8, 2.8, 1.9, '1.54M', 'labeled impressions\n(72 hours)')
card(s, 3.85, 1.8, 2.8, 1.9, '1.04M', 'test impressions\n(the next 78 hours)')
card(s, 6.9, 1.8, 2.8, 1.9, '~5%', 'watched\n(heavy imbalance)')
card(s, 9.95, 1.8, 2.8, 1.9, 'ROC AUC', 'one global ranking\nacross all rows', big_size=28)
bullets(s, [
    'Every column is masked: 584 numeric fields, categorical IDs, and 14 embedding vectors (7 user-side, 7 video-side, 32 dimensions each).',
    'I inferred roles from behaviour: user history and rates, video-side watch rates, video biases, video duration (feature54).',
    'Test lies after training in time, so validation has to look forward in time, never sideways.',
], 0.8, 4.1, 11.8, 2.6, size=18)

# 4. Why row independence is hard -------------------------------------------
s = new_slide('The strongest signal was off-limits', '1 · Approach', notes=(
    "Request structure is extremely predictive here. The chance that a request contains a watch changes sharply with how many videos it shows, "
    "and request size alone ranks rows with AUC 0.757. Within-request ranks lifted a LightGBM screen from 0.829 to 0.883. "
    "At serving time each row arrives alone, so none of that is available. My job was to recover as much as possible from one row."))
cd = CategoryChartData()
cd.categories = [str(i) for i in range(1, 11)]
cd.add_series('Requests with at least one watch', (0.1525, 0.2076, 0.2011, 0.1787, 0.1522, 0.1168, 0.1121, 0.1049, 0.0797, 0.0825))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.7), Inches(1.7), Inches(6.6), Inches(4.9), cd)
ch = gf.chart
style_chart(ch, legend=False)
ch.has_title = True
ch.chart_title.text_frame.text = 'Share of requests with a watch, by videos shown'
ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = True
ch.plots[0].series[0].format.fill.solid()
ch.plots[0].series[0].format.fill.fore_color.rgb = GREY
ch.value_axis.tick_labels.number_format = '0%'
ch.value_axis.tick_labels.number_format_is_linked = False
ch.value_axis.has_major_gridlines = False
ch.category_axis.has_title = True
ch.category_axis.axis_title.text_frame.text = 'Videos in the request'
ch.plots[0].gap_width = 60
bullets(s, [
    'Request size alone: AUC 0.757.',
    'Within-request ranks: LightGBM from 0.829 to 0.883.',
    'At serving, each row arrives alone: none of this exists.',
    'Goal: recover what I can from the row itself.',
], 7.7, 2.0, 5.2, 4.5, size=20, gap=14)

# 5. Validation design -------------------------------------------------------
s = new_slide('A validation process I could trust', '2 · Key ideas', notes=(
    "I used two forward-in-time folds. Weights and choices were picked on the earlier fold and then checked, frozen, on the primary fold. "
    "A change had to gain at least 0.0003 AUC on the primary fold and stay positive on the earlier fold before I spent GPU time refitting it on all data. "
    "Final models were refit on every labeled row with training lengths fixed in validation."))
text(s, 'Training window (72 h)', 0.8, 1.7, 6, 0.3, size=12, bold=True, color=GREY)
box(s, 0.8, 2.05, 6.3, 0.55, 'Earlier fold: train 710k', fill=GREY, size=13)
box(s, 7.15, 2.05, 2.6, 0.55, 'validate 300k', fill=TEAL, size=13)
box(s, 0.8, 2.8, 9.1, 0.55, 'Primary fold: train 1.23M', fill=NAVY, size=13)
box(s, 9.95, 2.8, 2.45, 0.55, 'validate 308k', fill=TEAL, size=13)
text(s, 'time →', 11.6, 3.45, 1, 0.3, size=12, color=GREY)
bullets(s, [
    'Choose models and blend weights on the earlier fold only.',
    'Confirm the frozen choice on the primary fold.',
    'Promotion gate: +0.0003 AUC on primary, positive on earlier, before any full refit.',
    'Paired request-level bootstrap intervals for small differences.',
    'Final refit on all 1,537,638 rows with training lengths frozen from validation.',
], 0.8, 3.9, 11.8, 3.0, size=18)

# 6. Staircase ---------------------------------------------------------------
s = new_slide('Validation predicted the private leaderboard', '2 · Key ideas', notes=(
    "This is the slide I'm proudest of. Eight row-only submissions, and validation, public and private moved together every time. "
    "From the CatBoost baseline S001 to S025 I gained 0.0286 private AUC: big jumps from better architectures first, then steady ensemble gains. From S003 on, the private score sits about 0.005 below validation, "
    "because test is further ahead in time; the gap was uniform, so the ranking of my ideas held."))
labels = ['S001', 'S002', 'S003', 'S004', 'S022', 'S023', 'S024', 'S025']
val = (0.816026, 0.827024, 0.840454, 0.840806, 0.841540, 0.841990, 0.842296, 0.842412)
pub = (0.80699, 0.81905, 0.83349, 0.83365, 0.83466, 0.83504, 0.83551, 0.83562)
prv = (0.80888, 0.82156, 0.83518, 0.83546, 0.83637, 0.83677, 0.83733, 0.83747)
cd = CategoryChartData()
cd.categories = labels
cd.add_series('Validation (primary fold)', val)
cd.add_series('Private leaderboard', prv)
cd.add_series('Public leaderboard', pub)
gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(0.6), Inches(1.6), Inches(7.6), Inches(5.2), cd)
ch = gf.chart
style_chart(ch)
for ser, color in zip(ch.plots[0].series, (TEAL, ORANGE, GREY)):
    ser.format.line.color.rgb = color
    ser.format.line.width = Pt(3)
    ser.marker.style = XL_MARKER_STYLE.CIRCLE
    ser.marker.size = 8
    ser.marker.format.fill.solid(); ser.marker.format.fill.fore_color.rgb = color
    ser.marker.format.line.color.rgb = color
    ser.smooth = False
ch.value_axis.minimum_scale = 0.805
ch.value_axis.maximum_scale = 0.845
ch.value_axis.major_unit = 0.005
ch.value_axis.tick_labels.number_format = '0.000'
ch.value_axis.tick_labels.number_format_is_linked = False
ch.value_axis.major_gridlines.format.line.color.rgb = RGBColor(0xE1, 0xE5, 0xEA)
table(s, [
    ['Step', 'Change', 'Private'],
    ['S001', 'CatBoost baseline', '0.80888'],
    ['S002', 'Vector-attention net', '0.82156'],
    ['S003', 'Single TabM k32', '0.83518'],
    ['S004', '4-model vote', '0.83546'],
    ['S022', '+ cosine XGBoost', '0.83637'],
    ['S023', '+ 4 trees, re-weighted', '0.83677'],
    ['S024', '+ duration, matches', '0.83733'],
    ['S025', '+ enriched XGB, TabM, DCN', '0.83747'],
], 8.5, 1.7, 4.4, [0.8, 2.6, 1.0], size=12, row_h=0.45, highlight=8)
text(s, '+0.0286 private AUC from S001 to S025, rising at every one of 7 steps', 8.5, 6.0, 4.4, 0.9, size=15, bold=True, color=ORANGE)

# 7. Embedding geometry -----------------------------------------------------
s = new_slide('Idea 1: does this user match this video?', '2 · Key ideas', notes=(
    "The dataset ships 7 user vectors and 7 video vectors. Comparing every user vector with every video vector gives 49 similarity scores, "
    "plus a dot product with adjacent bias terms. In the neural nets I add 91 pairwise vector comparisons. "
    "The chart ranks rows using each feature alone, so 0.5 is random. My two best similarities score 0.70, level with the strongest supplied features, two video-side watch rates. "
    "Video duration is only 0.66 alone, yet it is the feature the trees rely on most: it matters in combination, which is the next idea. "
    "Adding a tree model built on these similarities was my first big row-only gain."))
cd = CategoryChartData()
# Single-feature ROC AUC on all 1,537,638 training rows (feature value used directly as the score; duration inverted).
auc_items = [('feature53 (video bias)', 0.6142), ('feature493 (user history)', 0.6549), ('feature54 (video duration)*', 0.6574),
             ('feature352 (user rate)', 0.6833), ('cos(user30, video46)', 0.7006), ('cos(user32, video43)', 0.7016),
             ('feature419 (video-side rate)', 0.7043), ('feature418 (video-side rate)', 0.7066)]
cd.categories = [n for n, _ in auc_items]
cd.add_series('ROC AUC alone', [v for _, v in auc_items])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.6), Inches(6.9), Inches(4.9), cd)
ch = gf.chart
style_chart(ch, legend=False, size=11)
ch.has_title = True
ch.chart_title.text_frame.text = 'Each feature alone: ROC AUC (0.5 = random)'
ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = True
ser = ch.plots[0].series[0]
ser.format.fill.solid(); ser.format.fill.fore_color.rgb = TEAL
for idx in (4, 5):
    pt = ser.points[idx]
    pt.format.fill.solid(); pt.format.fill.fore_color.rgb = ORANGE
ch.value_axis.minimum_scale = 0.5
ch.value_axis.maximum_scale = 0.75
ch.value_axis.major_unit = 0.05
ch.value_axis.tick_labels.number_format = '0.00'
ch.value_axis.tick_labels.number_format_is_linked = False
ch.value_axis.has_major_gridlines = False
pl_ = ch.plots[0]
pl_.gap_width = 50
pl_.has_data_labels = True
pl_.data_labels.number_format = '0.000'
pl_.data_labels.number_format_is_linked = False
pl_.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
pl_.data_labels.font.size = Pt(10)
text(s, '*Longer videos are watched less; AUC shown for the inverted direction. 1.54M training rows.', 0.7, 6.5, 6.8, 0.35, size=10, color=GREY)
bullets(s, [
    '7 user × 7 video vectors give 49 cosines and 49 dot + bias scores, plus vector norms.',
    'Neural nets also see 91 pairwise vector comparisons.',
    'My two best similarities (orange) match the strongest supplied features, at AUC 0.70 alone.',
    'Adding a cosine-based XGBoost to S004: +0.00077 validation, +0.00101 public (S022).',
], 7.8, 1.9, 5.1, 4.8, size=17, gap=12)

# 8. Duration ---------------------------------------------------------------
s = new_slide('Idea 2: compare the video to the viewer’s habits', '2 · Key ideas', notes=(
    "Video length is the feature the trees rely on most: short videos are watched about twice as often. "
    "But length matters relative to how long this viewer usually watches, and how long people usually watch this video. "
    "I built 36 features comparing the video's duration with 18 watch-time fields, 10 about the viewer and 8 about the video, "
    "as differences and log-ratios. That lifted a depth-6 XGBoost by 0.0003 AUC on its own."))
cd = CategoryChartData()
cd.categories = ['Videos up to 60 s', 'Videos over 60 s']
cd.add_series('Watch rate', (0.0713, 0.0371))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.8), Inches(1.7), Inches(5.2), Inches(4.9), cd)
ch = gf.chart
style_chart(ch, legend=False, size=13)
ser = ch.plots[0].series[0]
ser.format.fill.solid(); ser.format.fill.fore_color.rgb = ORANGE
ser.points[1].format.fill.solid(); ser.points[1].format.fill.fore_color.rgb = GREY
ch.value_axis.tick_labels.number_format = '0%'
ch.value_axis.tick_labels.number_format_is_linked = False
ch.value_axis.has_major_gridlines = False
ch.value_axis.maximum_scale = 0.08
pl = ch.plots[0]
pl.has_data_labels = True
pl.data_labels.number_format = '0.0%'
pl.data_labels.number_format_is_linked = False
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
pl.data_labels.font.size = Pt(16)
pl.data_labels.font.bold = True
pl.gap_width = 80
bullets(s, [
    'Short videos are watched about twice as often (training data, earlier fold).',
    '36 features: duration vs 18 watch-time fields (10 user, 8 video), as difference and log-ratio.',
    'Depth-6 XGBoost: 0.84108 to 0.84138 standalone (+0.0003).',
    'Became a permanent part of later models and blends.',
    'Same idea for rates: user × video rate products and log-odds sums (32), best cosines crossed with rates and duration (11), watch-time ratios, time of day and content age.',
], 6.5, 1.8, 6.4, 5.0, size=17, gap=10)

# 9. Learned matches --------------------------------------------------------
s = new_slide('Idea 3: learn how user and video spaces line up', '2 · Key ideas', notes=(
    "User and video embeddings don't have to share axes. I learned, on training rows only, a rotation that lines up each user/video vector pair, "
    "and a set of 24 reference matches per pair. At test time these are frozen matrix multiplies and distances on one row. "
    "Each added a small gain, positive on both folds, and together they pushed the blend past my refit gate."))
box(s, 0.8, 1.9, 3.6, 1.3, ['User vector + video vector', 'from one row'], fill=LIGHT, color=NAVY, size=16)
arrow(s, 4.55, 2.35, 0.7, 0.45)
box(s, 5.4, 1.9, 3.3, 1.3, ['Frozen rotation / landmarks', 'fitted on training rows only'], fill=TEAL, size=16)
arrow(s, 8.85, 2.35, 0.7, 0.45)
box(s, 9.7, 1.9, 3.1, 1.3, ['Match features', '60 aligned + 72 distances'], fill=NAVY, size=16)
table(s, [
    ['Added to the blend', 'Earlier fold Δ', 'Primary fold Δ'],
    ['Paired rotations (10% XGBoost)', '+0.000019', '+0.000038'],
    ['Match landmarks (5% XGBoost)', '+0.000003', '+0.000011'],
    ['Combined result (S024)', '+0.000343 vs S023 base*', '+0.000307 vs S023 base*'],
], 0.8, 3.7, 11.9, [5.3, 3.3, 3.3], size=15, row_h=0.5, highlight=3)
text(s, '*Validation gain of the full S024 recipe over S023, including the duration and neural additions. Small steps, but positive on both folds every time.', 0.8, 5.9, 11.9, 0.8, size=14, color=GREY)

# 10. Model families ---------------------------------------------------------
s = new_slide('Different models, useful disagreement', '2 · Key ideas', notes=(
    "AUC only cares about the order of rows, so I compare models with Spearman rank correlation: does this model rank rows the same way as the other 18? "
    "The XGBoost models all rank almost identically, 0.99 or higher, so stacking more of them adds little. The neural models rank differently. "
    "But disagreement alone is not enough: a weak model also disagrees because of its own mistakes. LightGBM and the quantile MLP look the same here, "
    "weak alone and the most different, yet only the quantile MLP improved the blend and made the best 6-model subset. Testing the blend is what separates "
    "useful disagreement from noise."))
xy = XyChartData()
trees = [('LightGBM', 0.9511, 0.82558), ('XGB d12', 0.9921, 0.84029), ('XGB d12 rich', 0.9941, 0.84086), ('XGB d6', 0.993, 0.84065), ('XGB d6 rich', 0.9947, 0.84108), ('XGB duration', 0.9951, 0.841), ('XGB compact', 0.9933, 0.84049), ('XGB rotations', 0.9932, 0.84054), ('XGB learned lm', 0.9936, 0.8405), ('XGB random lm', 0.9937, 0.84056), ('XGB 1,240 feats', 0.9957, 0.8414)]
nets = [('TabM k32', 0.9931, 0.84046), ('TabM k8', 0.9912, 0.83993), ('DCNv2 r32', 0.9884, 0.83893), ('Gated MLP', 0.9561, 0.82674), ('Quantile MLP', 0.9527, 0.82668), ('Q-TabM s42', 0.9914, 0.84067), ('Q-TabM s43', 0.9924, 0.84082), ('DCNv2 r64', 0.9814, 0.83791)]
for name, pts in (('Trees (XGBoost, LightGBM)', trees), ('Neural (TabM, DCNv2, MLP)', nets)):
    se = xy.add_series(name)
    for _, x, y in pts:
        se.add_data_point(x, y)
gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER, Inches(0.6), Inches(1.6), Inches(6.6), Inches(5.2), xy)
ch = gf.chart
style_chart(ch, size=11)
show = {'LightGBM', 'Quantile MLP', 'Gated MLP', 'DCNv2 r64'}
for ser, color, pts in zip(ch.plots[0].series, (TEAL, ORANGE), (trees, nets)):
    ser.marker.style = XL_MARKER_STYLE.CIRCLE
    ser.marker.size = 10
    ser.marker.format.fill.solid(); ser.marker.format.fill.fore_color.rgb = color
    ser.marker.format.line.color.rgb = color
    ser.format.line.fill.background()
    for i, (nm, _, _) in enumerate(pts):
        if nm in show:
            dl = ser.points[i].data_label
            dl.has_text_frame = True
            dl.text_frame.text = nm
            dl.position = {'Quantile MLP': XL_LABEL_POSITION.LEFT, 'Gated MLP': XL_LABEL_POSITION.RIGHT, 'LightGBM': XL_LABEL_POSITION.RIGHT}.get(nm, XL_LABEL_POSITION.LEFT)
            dl.font.size = Pt(11)
ch.value_axis.has_title = True
ch.value_axis.axis_title.text_frame.text = 'AUC alone (held-out)'
ch.category_axis.has_title = True
ch.category_axis.axis_title.text_frame.text = 'Spearman rank correlation with the other 18 models'
ch.value_axis.minimum_scale = 0.824
ch.value_axis.maximum_scale = 0.843
ch.value_axis.major_unit = 0.004
ch.value_axis.tick_labels.number_format = '0.000'
ch.value_axis.tick_labels.number_format_is_linked = False
ch.category_axis.minimum_scale = 0.94
ch.category_axis.maximum_scale = 1.0
ch.category_axis.major_unit = 0.01
ch.category_axis.tick_labels.number_format = '0.00'
ch.category_axis.tick_labels.number_format_is_linked = False
ch.value_axis.major_gridlines.format.line.color.rgb = RGBColor(0xE1, 0xE5, 0xEA)
text(s, '10 XGBoost + 4 TabM, all 0.99+', 2.6, 1.55, 3.4, 0.35, size=11, bold=True, color=NAVY, align=PP_ALIGN.RIGHT)
bullets(s, [
    'Spearman: do two models rank rows the same way? (AUC only depends on ranking.)',
    'XGBoost models all agree (0.99 or higher): more of them adds little.',
    'Neural models rank differently: that is where blend gains came from.',
], 7.5, 1.75, 5.4, 2.8, size=16, gap=8)
table(s, [
    ['', 'AUC alone', 'Spearman', 'In best 6?'],
    ['LightGBM', '0.826', '0.951', 'No'],
    ['Quantile MLP', '0.827', '0.953', 'Yes'],
], 7.5, 4.45, 5.4, [1.9, 1.15, 1.15, 1.2], size=13, row_h=0.42, highlight=2)
text(s, 'Equally weak and different, but only one helped the blend: disagreement must be tested, not assumed.', 7.5, 5.85, 5.4, 0.9, size=14, bold=True, color=ORANGE)

# 11. Ensemble ----------------------------------------------------------------
s = new_slide('The final model: 19 models, one row at a time', '3 · Main steps', notes=(
    "The ensemble grew in three stages, each one validated on both folds before I refit it on all data. "
    "Every combination is a fixed, per-row average of probabilities or log-odds, so the score for a row never depends on other rows in the test set."))
box(s, 0.7, 1.8, 3.7, 2.9, ['Stage 1 · S004 base', '4 models', 'TabM k32 45% · TabM k8 22.5%', 'DCNv2 22.5% · LightGBM 10%'], fill=GREY, size=17)
arrow(s, 4.55, 3.0, 0.6, 0.45)
box(s, 5.3, 1.8, 3.7, 2.9, ['Stage 2 · S024', '+11 models = 15', '6 XGBoost views + duration,', 'rotations, landmarks, 2 MLPs', 'hybrid prob/log-odds pooling'], fill=TEAL, size=17)
arrow(s, 9.15, 3.0, 0.6, 0.45)
box(s, 9.9, 1.8, 3.0, 2.9, ['Stage 3 · S025', '+4 models = 19', 'log-odds blend:', '7/11 S024 · 2/11 XGB', '1/11 TabM · 1/11 DCNv2'], fill=ORANGE, size=17)
bullets(s, [
    'Weights chosen on the earlier fold only, then confirmed frozen on the primary fold.',
    'All scalers, vocabularies, rotations and landmarks fitted on training data and frozen.',
    'Pointwise blend: no test-set ranks or batch statistics.',
], 0.7, 5.1, 12.2, 1.8, size=18)

# 12. What didn't work --------------------------------------------------------
s = new_slide('Three ideas that looked good and failed', '4 · Results & learnings', notes=(
    "Most ideas didn't survive both folds, and killing them quickly mattered as much as finding the winners. Three were instructive. "
    "First, CatBoost with video and creator IDs: IDs are very predictive inside the training window, but test is the next three days, with new videos "
    "and shifted popularity, so the model memorised IDs and the blend lost 0.00116. "
    "Second, up-weighting watched rows: the classic fix for a 5% positive rate, but AUC only depends on ranking, so reweighting barely moves it, "
    "and the tiny gain on one fold reversed on the other. "
    "Third, a 24-axis embedding rotation: a richer version of a feature that worked. It won on the earlier fold and lost on the primary fold, "
    "exactly what the two-fold gate exists to catch, so I kept the 12-axis version. "
    "Others I dropped: train-only watch-rate priors, separate short/long-video models, category embeddings, and an enriched LightGBM."))
cards = [
    ('CatBoost with video & creator IDs', '−0.00116', 'blend AUC',
     ['IDs are very predictive inside', 'the training window, but test', 'is the next 3 days: new videos,', 'shifted popularity.', 'It memorised IDs.']),
    ('Up-weighting watched rows (2×, 5×)', '+0.00002 / −0.00003', 'earlier / primary fold',
     ['The classic fix for 5% positives.', 'But AUC only depends on', 'ranking, so reweighting barely', 'moves it, and the small gain', 'did not transfer.']),
    ('24-axis embedding rotation', '+0.00003 / −0.00003', 'earlier / primary fold',
     ['A richer version of a feature', 'that worked. Won on one fold,', 'lost on the other: what the', 'two-fold gate exists to catch.', 'Kept 12 axes instead.']),
]
for i, (head, num, sub, why) in enumerate(cards):
    left = 0.7 + i * 4.15
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(1.6), Inches(3.9), Inches(4.0))
    shp.adjustments[0] = 0.06; shp.fill.solid(); shp.fill.fore_color.rgb = LIGHT; shp.line.fill.background(); shp.shadow.inherit = False
    text(s, head, left + 0.2, 1.75, 3.5, 0.75, size=17, bold=True, color=NAVY, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, num, left + 0.2, 2.55, 3.5, 0.6, size=24, bold=True, color=RED, align=PP_ALIGN.CENTER)
    text(s, sub, left + 0.2, 3.1, 3.5, 0.35, size=12, color=GREY, align=PP_ALIGN.CENTER)
    text(s, why, left + 0.2, 3.55, 3.5, 2.0, size=15, color=NAVY, align=PP_ALIGN.CENTER)
text(s, 'Also dropped: train-only watch-rate priors, separate short/long-video models, category embeddings, enriched LightGBM.',
     0.7, 5.9, 12.0, 0.4, size=13, color=GREY)

# 13. Serving ---------------------------------------------------------------
s = new_slide('Production: pick accuracy vs latency', '4 · Results & learnings', notes=(
    "All three options are row-independent and were scored as late submissions. The 19-model ensemble reproduced on CPU gets exactly 0.83747. "
    "The best six models keep essentially all of it, 0.83740, at about 19 milliseconds per request. A single depth-10 XGBoost distilled from the ensemble, "
    "trained on real labels plus the ensemble's soft labels on unlabeled rows, gets 0.83684 at about 2.8 milliseconds and scores a million rows in 39 seconds. "
    "Per-request latency is on one M1 CPU. The 19-model latency is dominated by a generic scikit-learn preprocessing step that I would rewrite for serving."))
table(s, [
    ['Option', 'Models', 'Private AUC', 'Latency / request', '1.04M rows (CPU)'],
    ['S025 ensemble (reproduced on CPU)', '19', '0.83747', '~530 ms*', '22 min'],
    ['Best subset', '6', '0.83740', '~19 ms', '~7 min'],
    ['Distilled XGBoost (depth 10)', '1', '0.83684', '~2.8 ms', '39 s'],
], 0.7, 1.75, 12.0, [4.4, 1.3, 1.9, 2.3, 2.1], size=16, row_h=0.6, highlight=3)
bullets(s, [
    'All late submissions; same row-only features; latency on one Apple M1 CPU, one request = one row.',
    '6 models (3 XGBoost, quantile MLP, quantile TabM, DCNv2) keep 99.99% of the ensemble AUC at 1/3 of the compute.',
    'Distillation: one depth-10 XGBoost trained on labels + the ensemble’s soft labels (3× weight) on unlabeled test rows.',
    '*Dominated by generic scikit-learn preprocessing of 4 base models; ~50 ms once rewritten as lookups.',
], 0.7, 4.6, 12.0, 2.3, size=16, gap=8)

# 14. Lessons ----------------------------------------------------------------
# 15. Thank you ---------------------------------------------------------------
page['n'] += 1
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background(); bg.shadow.inherit = False
text(s, 'Thank you', 0.8, 1.6, 11.5, 1.0, size=48, bold=True, color=WHITE)
text(s, 'Questions?', 0.8, 2.6, 11.5, 0.8, size=28, color=ORANGE)
text(s, [
    'Code & write-up:  github.com/dgattupalli696/sharechat-recsys/tree/main/final_s025',
    'Trained models:  github.com/dgattupalli696/sharechat-recsys/releases/tag/s025-final',
    'Final submission S025 (58816244):  0.83747 private  ·  0.83562 public  ·  0.84241 validation',
], 0.8, 4.0, 11.8, 2.0, size=18, color=RGBColor(0xC9, 0xD3, 0xE0))
s.notes_slide.notes_text_frame.text = 'Thank you. Happy to take questions.'

# 16. Pipeline ----------------------------------------------------------------
s = new_slide('From raw rows to a submission', '3 · Main steps', notes=(
    "Here is the whole pipeline end to end. Data: train and test parquet, with request_id dropped before anything else. "
    "Features: built from one row only, up to 1,240 per row. Training: tree models and neural networks on Kaggle T4 GPUs. "
    "Validation: two forward-in-time folds with a promotion gate. Submission: refit on all labeled rows, freeze every preprocessor, "
    "score each test row and blend with a fixed formula. I'll run exactly this inference path live in the demo."))
steps = [
    ('Data', ['1.54M train', '1.04M test', 'request_id', 'dropped first'], GREY),
    ('Features', ['up to 1,240/row', 'raw fields', '49 cosines', 'duration, rates'], TEAL),
    ('Training', ['Kaggle T4 GPUs', 'gradient-boosted', 'trees + neural', 'networks'], NAVY),
    ('Validation', ['2 forward folds', 'promotion gate', 'both folds +'], TEAL),
    ('Submission', ['refit all rows', 'frozen prep', 'pointwise blend'], ORANGE),
]
for i, (head, lines, fill) in enumerate(steps):
    left = 0.6 + i * 2.5
    box(s, left, 1.9, 2.15, 2.6, [head, *lines], fill=fill, size=20)
    if i < 4:
        arrow(s, left + 2.17, 3.0, 0.3, 0.4)
bullets(s, [
    'Everything a test row needs is computed from that row plus parameters frozen from training data.',
    'Same code path for validation, the Kaggle submission and the live demo.',
], 0.6, 5.0, 12.2, 1.6, size=18)

# 18. Backup: feature inventory ---------------------------------------------------
s = new_slide('Backup: the 1,240 row features', 'Backup', notes=(
    "Backup for Q&A. Every feature is computed from one row. The largest groups are the raw fields and raw embedding values; "
    "the engineered groups are user-video similarities, duration against viewing habits, and user × video rate combinations."))
table(s, [
    ['Group', 'Count', 'What it is'],
    ['Raw numeric fields', '584', 'Every scalar column: hour, counters, user and video rates, history, duration, biases'],
    ['Raw embedding values', '448', '14 vectors × 32 numbers (7 user-side, 7 video-side)'],
    ['Vector lengths', '14', 'Norm of each embedding vector'],
    ['Dot + bias scores', '49', 'dot(user, video) + user bias + video bias, for every user × video pair'],
    ['Cosine similarities', '49', 'Angle between every user × video pair'],
    ['Duration vs watch-time history', '36', 'Video length vs 18 watch-time fields (10 user-level, 8 video-level): difference and log-ratio'],
    ['User × video rate combinations', '32', '4 user rates × 4 video rates: product and log-odds sum'],
    ['Best-cosine crosses', '11', 'Top two cosines × video rate, user rate, duration, user watch-time'],
    ['Watch-time ratios', '9', 'User vs video watch-time, log-ratio'],
    ['Time features', '5', 'Content age in days (3) and hour of day as sine and cosine'],
    ['Engagement ratios', '3', 'Ratios between user rates and between video rates'],
    ['Total', '1,240', 'Plus, in some models: 60 rotation matches, 72 landmark distances, 91 vector-pair comparisons'],
], 0.7, 1.55, 12.0, [3.6, 1.1, 7.3], size=12, row_h=0.39, highlight=12)

# Reorder into the four requested sections, then number the pages.
order = [0, 1, 2, 3, 6, 7, 8, 4, 5, 9, 14, 10, 11, 12, 13, 15]
ids = prs.slides._sldIdLst
items = list(ids)
assert len(items) == len(order)
for el in items:
    ids.remove(el)
for k in order:
    ids.append(items[k])
for n, slide in enumerate(prs.slides, 1):
    if 1 < n < len(prs.slides) - 1:
        text(slide, str(n), 12.6, 7.0, 0.5, 0.3, size=11, color=GREY, align=PP_ALIGN.RIGHT)

prs.save(OUT)
print('Saved', OUT, 'with', len(prs.slides), 'slides')
