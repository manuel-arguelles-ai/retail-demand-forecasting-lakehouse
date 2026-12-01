"""Genera docs/arquitectura/arquitectura.drawio (draw.io, iconos oficiales img/lib/azure2/...). Uso: python tools/generar_diagrama.py"""
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parent.parent / "docs" / "arquitectura" / "arquitectura.drawio"
AZ = "img/lib/azure2/"
ICON = {"db": AZ + "analytics/Azure_Databricks.svg", "adf": AZ + "databases/Data_Factory.svg", "adls": AZ + "storage/Data_Lake_Storage_Gen1.svg",
        "id": AZ + "identity/Managed_Identities.svg", "rg": AZ + "general/Resource_Groups.svg", "devops": AZ + "devops/Azure_DevOps.svg"}
F = "fontFamily=Segoe UI;"
cells, nid = [], [10]


def zona(i, label, x, y, w, h, color, fill="none"):
    cells.append(f'<mxCell id="{i}" value="{escape(label)}" style="rounded=1;arcSize=3;whiteSpace=wrap;html=1;{F}fontSize=12;fontStyle=1;verticalAlign=top;align=left;spacingLeft=12;spacingTop=6;'
                 f'fillColor={fill};strokeColor={color};fontColor={color};dashed=1;dashPattern=6 4;strokeWidth=2;" vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')


def nodo(i, label, x, y, icon=None, kind="svc", w=150, h=70):
    col = {"svc": ("#ffffff", "#2e8b57"), "data": ("#eaf2fb", "#2e75b6"), "ext": ("#fdeaea", "#e5675a"), "ml": ("#fff4e5", "#e07b00"), "todo": ("#f2f2f2", "#999999")}[kind]
    dash = "dashed=1;" if kind == "todo" else ""
    if icon:   # icono arriba, texto debajo (estilo de arquitectura de Azure)
        style = f"shape=image;aspect=fixed;image={ICON[icon]};verticalLabelPosition=bottom;verticalAlign=top;labelPosition=center;align=center;html=1;{F}fontSize=11;"
        cells.append(f'<mxCell id="{i}" value="{escape(label).replace(chr(10), '&#xa;')}" style="{style}" vertex="1" parent="1"><mxGeometry x="{x + w // 2 - 20}" y="{y}" width="40" height="40" as="geometry"/></mxCell>')
    else:
        cells.append(f'<mxCell id="{i}" value="{escape(label).replace(chr(10), '&#xa;')}" style="rounded=1;arcSize=14;whiteSpace=wrap;html=1;{F}fontSize=11;fillColor={col[0]};strokeColor={col[1]};strokeWidth=2;{dash}" vertex="1" parent="1">'
                     f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')


def flecha(a, b, label="", dashed=False, ex=None, ey=None):
    nid[0] += 1
    st = f"endArrow=block;html=1;{F}fontSize=10;strokeWidth=2;strokeColor=#44546a;" + ("dashed=1;strokeColor=#888888;" if dashed else "")
    cells.append(f'<mxCell id="e{nid[0]}" value="{escape(label)}" style="{st}" edge="1" parent="1" source="{a}" target="{b}"><mxGeometry relative="1" as="geometry"/></mxCell>')


def badge(n, x, y):
    cells.append(f'<mxCell id="b{n}" value="{n}" style="ellipse;whiteSpace=wrap;html=1;{F}fontSize=11;fontStyle=1;fillColor=#1b2733;strokeColor=#ffffff;fontColor=#ffffff;aspect=fixed;" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="22" height="22" as="geometry"/></mxCell>')


cells.append(f'<mxCell id="title" value="Retail Demand Forecasting Lakehouse — arquitectura de componentes" style="text;html=1;fontSize=18;fontStyle=1;{F}align=left;fontColor=#1b2733;" vertex="1" parent="1"><mxGeometry x="20" y="10" width="1400" height="30" as="geometry"/></mxCell>')
zona("zf", "Fuente", 20, 70, 190, 150, "#e5675a")
zona("zrg", "Azure · rg-tsdemand-cus-001 (centralus) · Bicep", 230, 70, 390, 280, "#2e75b6", "#fafcff")
zona("zdb", "Azure Databricks · dbw-pede-margue-dev-cus-001 · serverless, sin NAT · catálogo tsdemand", 640, 70, 880, 490, "#e07b00", "#fffaf5")
zona("zci", "Entrega como código", 20, 580, 1500, 110, "#7d3c98")

nodo("gh", "🐙 GitHub público\nCSV sintéticos (semilla fija)", 35, 110, kind="ext", w=160, h=70)
nodo("adf", "ADF pl_tsdemand_ingest\nidentidad administrada", 245, 125, icon="adf", w=170)
nodo("adls", "ADLS Gen2 · contenedor tsdemand\nlanding/ (Volume externo)", 435, 125, icon="adls", w=170)
nodo("ac", "Access Connector\nrol solo sobre el contenedor", 435, 250, icon="id", w=170)
nodo("br", "🟤 Bronze\ntodo texto · Auto Loader", 660, 125, kind="data")
nodo("si", "⚪ Silver · MERGE\ncuarentena con motivo", 860, 125, kind="data")
nodo("go", "🟡 Gold\nfact_demand_daily", 1060, 125, kind="data")
nodo("ca", "Calidad: contratos +\nconstraints + deriva", 1260, 125, kind="todo")
nodo("pe", "Perfilamiento de series\nADI/CV², ADF/KPSS, STL", 1060, 255, kind="ml")
nodo("bt", "Escalera + origen móvil\nETS · TSB · LightGBM", 860, 255, kind="ml")
nodo("pr", "Probabilístico\ncuantiles y conformal", 660, 255, kind="ml")
nodo("uc", "Unity Catalog\nmodelo demand_global_h28", 1260, 255, icon="db", w=170)
nodo("je", "Jerarquía · MinT\n1.072 nodos · Prophet", 660, 385, kind="ml")
nodo("an", "Anomalías y\ncambios de régimen", 860, 385, kind="ml")
nodo("ml", "MLOps: PSI, challenger,\nregla de reentrenamiento", 1060, 385, kind="ml")
nodo("va", "98 · Validación vs\noráculo pandas", 1260, 385, kind="svc")
nodo("bi", "Bicep (infra/)\nRG · ADLS · ACC · ADF", 35, 615, kind="svc")
nodo("ci", "GitHub Actions CI\npruebas offline", 435, 615, kind="svc")
nodo("bu", "Asset Bundle\n9 jobs · orquestador", 835, 615, kind="svc")
nodo("ado", "azure-pipelines.yml\n(ejemplo, no ejecutado)", 1235, 615, kind="todo")

for a, b, t, d in [("gh", "adf", "", False), ("adf", "adls", "", False), ("adls", "br", "", False), ("br", "si", "", False), ("si", "go", "", False), ("go", "pe", "", False),
                   ("pe", "bt", "", False), ("bt", "pr", "", False), ("pr", "je", "", False), ("je", "an", "", False), ("an", "ml", "", False), ("ml", "va", "", False),
                   ("go", "ca", "valida", True), ("ml", "uc", "registra", True), ("ac", "adls", "UC → ADLS", True)]:
    flecha(a, b, t, d)
for n, (x, y) in enumerate([(35, 100), (245, 120), (435, 120), (660, 115), (860, 115), (1060, 115), (1060, 245), (860, 245), (660, 245), (660, 375), (860, 375), (1060, 375)], 1):
    badge(n, x + 130 if n in (1, 4, 5, 6, 7, 8, 9, 10, 11, 12) else x + 122, y)
leyenda = ("Qué ocurre en cada paso: 1 los CSV sintéticos viven en GitHub · 2 ADF los copia al landing y dispara el orquestador · 3 Auto Loader los lee desde el Volume externo · "
           "4 Bronze los conserva como texto · 5 Silver limpia, pone en cuarentena y hace MERGE idempotente (datos tardíos y correcciones) · 6 Gold arma el hecho con jerarquías y calendario · "
           "7 perfilamiento específico de series · 8 escalera de modelos con validación de origen móvil · 9 cuantiles y conformal con su cobertura · 10 reconciliación jerárquica y Prophet agregado · "
           "11 anomalías y cambios de régimen contra la verdad del generador · 12 monitoreo, regla de reentrenamiento y validación final contra el oráculo.")
cells.append(f'<mxCell id="leg" value="{escape(leyenda)}" style="text;html=1;whiteSpace=wrap;{F}fontSize=11;align=left;verticalAlign=top;fontColor=#44546a;" vertex="1" parent="1"><mxGeometry x="20" y="710" width="1500" height="70" as="geometry"/></mxCell>')
xml = ('<mxfile host="app.diagrams.net"><diagram name="Retail Demand Forecasting — arquitectura" id="arq"><mxGraphModel dx="1600" dy="900" grid="1" gridSize="10" page="1" pageScale="1" pageWidth="1560" pageHeight="800" background="#ffffff"><root>'
       '<mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")
OUT.write_text(xml)
print(OUT, len(cells), "celdas")
