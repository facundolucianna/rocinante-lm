"""Tests de los limpiadores de aparato editorial y boilerplate de Gutenberg."""

from __future__ import annotations

import pytest

from rocinante.data.clean import (
    _cut_at_heading,
    html_to_text,
    normalize_text,
    ocr_to_text,
    strip_editorial_apparatus,
    strip_gutenberg_boilerplate,
    wikitext_to_text,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # Nota de una línea + puntuación desplazada que vuelve al verso
        (
            "“Todopoderoso N \n X Nota del editor digital Verso hipermétrico. RDC. \n.”\n\nsigue",
            "“Todopoderoso.”\n\nsigue",
        ),
        # Nota multilínea indentada + coma desplazada tras líneas en blanco
        (
            (
                "Hicieron a Venus maya N \n X Nota del editor Romance en el que\n"
                "                                    sangrar solamente el verso.\n"
                "                                  \n ,\n\nOtro verso"
            ),
            "Hicieron a Venus maya,\n\nOtro verso",
        ),
        # Sin puntuación desplazada: no se come el salto de estrofa
        (
            (
                "del obispo N \n X Nota del editor Este verso falta.\n"
                "                                    Pelayo).\n\nSiguiente estrofa"
            ),
            "del obispo\n\nSiguiente estrofa",
        ),
        # Nota suelta en el reparto, hasta la línea en blanco
        (
            (
                "CIEGA:\nNota del editor digital: No se reproduce el elenco,\n"
                "se han separado personajes.\n\nJornada I"
            ),
            "CIEGA:\n\n\nJornada I",
        ),
    ],
)
def test_strip_editorial_apparatus(raw: str, expected: str) -> None:
    assert strip_editorial_apparatus(raw) == expected


def test_strip_editorial_apparatus_keeps_plain_verse() -> None:
    text = "En un lugar de la Mancha, N...\nY dijo: «Nota bene».\n"
    assert strip_editorial_apparatus(text) == text


def test_gutenberg_footer_before_end_marker_is_removed() -> None:
    raw = (
        "*** START OF THE PROJECT GUTENBERG EBOOK X ***\n\nTexto de la obra.\n\n"
        "End of Project Gutenberg's X, by Autor\n\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK X ***\nLicencia..."
    )
    assert strip_gutenberg_boilerplate(raw) == "Texto de la obra."


def test_gutenberg_old_small_print_inside_body_is_removed() -> None:
    raw = (
        "*** START OF THE PROJECT GUTENBERG EBOOK LA CELESTINA ***\n\n"
        "*** x-header ***\n**This is a COPYRIGHTED Project Gutenberg Etext, Details Below**\n"
        "Licencia larga en inglés...\n"
        "*SMALL PRINT! Ver.04.29.93 FOR COPYRIGHT PROTECTED ETEXTS*END*\n\n"
        "**This is a COPYRIGHTED Project Gutenberg Etext, Details Below**\n"
        "The Project Gutenberg Etext of La Celestina by Fernando de Rojas\n\n"
        "LA CELESTINA\n\nTexto.\n\n"
        "End of this is COPYRIGHTED Project Gutenberg Etext, Details Below\n"
        "*** x-header ***\n\n*** END OF THE PROJECT GUTENBERG EBOOK LA CELESTINA ***\n"
    )
    out = strip_gutenberg_boilerplate(raw)
    assert out.startswith("LA CELESTINA")
    assert out.endswith("Texto.")
    assert "Gutenberg" not in out


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # Líneas que son solo laguna: se borran sin dejar un falso corte de estrofa
        (
            (
                "y así por hoy más conviene\n[.......................ós?]\n"
                "[......................ene?]\nirnos."
            ),
            "y así por hoy más conviene\nirnos.",
        ),
        (
            "cosas que han asegurado.\n«[····-er.]»\nMás me aflige",
            "cosas que han asegurado.\nMás me aflige",
        ),
        # Lagunas dentro de una línea: se quita la marca (y el espacio previo)
        ("Esso dize a [...], pues tanto", "Esso dize a, pues tanto"),
        ("al[...] fue [·····] ok […]", "al fue ok"),
        ("[...] los grandes todos,", "los grandes todos,"),
        # Corchetes editoriales que NO son lagunas se respetan
        (
            "[ARROYO], soldado\n[Aparte]\n(Vase.)",
            "[ARROYO], soldado\n[Aparte]\n(Vase.)",
        ),
        ("Esto es... [nota] y aquello...", "Esto es... [nota] y aquello..."),
    ],
)
def test_normalize_text_removes_lacunas(raw: str, expected: str) -> None:
    assert normalize_text(raw) == expected


def test_wikitext_to_text() -> None:
    wikitext = (
        "{{Encabezado\n|título=[[La Celestina (1913)|La Celestina]]\n"
        "|próximo = [[La Celestina (1913)/Aucto primero|Aucto primero]]}}\n\n"
        '<div class="prose">\n== Acto primero ==\nARGUMENTO DEL PRIMER AUTO\n\n'
        "CALISTO.-  En esto veo, ''Melibea'', la grandeza de [[Dios]].\n\n"
        "CALISTO  <br>\n:::Non puppim retinens\n"
        "{{c|[[Imagen:Fin1.jpg]]}}\n<center>FIN</center>\n</div>\n"
        "[[Categoría:La Celestina (1913)| ]]"
    )
    assert wikitext_to_text(wikitext) == (
        "Acto primero\nARGUMENTO DEL PRIMER AUTO\n\n"
        "CALISTO.- En esto veo, Melibea, la grandeza de Dios.\n\n"
        "CALISTO\nNon puppim retinens\n\nFIN"
    )


def test_cut_at_heading_drops_editorial_index() -> None:
    chapters = ["Aucto 1", "versos\n== Refranes y frases proverbiales ==\nA,\n", "más"]
    assert _cut_at_heading(chapters, "Refranes y frases proverbiales", "x") == [
        "Aucto 1",
        "versos\n",
    ]
    with pytest.raises(ValueError, match="stop_at_heading"):
        _cut_at_heading(chapters, "No existe", "x")


def test_html_to_text_keeps_poem_and_drops_wikisource_chrome() -> None:
    page = (
        '<div class="mw-parser-output"><div id="conv-idiomas" style="display:none;">x</div>'
        "<style>.a{b:c}</style>"
        '<div class="noprint ws-noexport" id="headertemplate">Obras poéticas (1877)</div>'
        '<div id="ws-data" class="ws-noexport" style="display:none">'
        '<span class="ws-author">Autor:X</span></div>'
        '<span><span class="pagenum" id="11" title="Página:x.pdf/45"></span></span>'
        '<h3 class="ws-h3"><div>XVI.</div></h3>'
        '<div class="poem"><p><span class="mw-poem-indented">Á la ribera de la mar sentada</span><br />'
        'Sobre el sepulcro de Ayax Telamon,<sup class="reference">[1]</sup><br />\n'
        "Moviendo contra Grecia indignacion.&#32;</p></div>"
        '<ol class="references"><li>nota del editor</li></ol></div>'
    )
    assert html_to_text(page) == (
        "XVI.\n\nÁ la ribera de la mar sentada\n"
        "Sobre el sepulcro de Ayax Telamon,\n"
        "Moviendo contra Grecia indignacion."
    )


def test_ocr_to_text_rebuilds_dialogue() -> None:
    raw = (
        "Introducción del editor...\n\nDIÁLOGO\n\nSOBRE  LA  VIDA  DEL  CAMPO.\n\n"
        "SELANIO. \nCon  grandísimo  deseo  he  vivido , discreta  y her-\n"
        "mosa  Señora  mia ; ¡ Dichoso\n\nXIV\n\nDIÁLOGO\n\npor  cierto !\n\n"
        "SILLEKIA. \nUn  poco  más  blanda  la  mano.\n\n"
        "ENTRE  S1LLENIA  Y SE  LANIO.  XxxV\n\n"
        "SELAjSTIO. \nÉl  guarde  tanta  hermosura.\n\nFINIS.\n\nPARTE PRIMERA."
    )
    text = ocr_to_text(
        raw,
        "SOBRE LA VIDA DEL CAMPO.",
        "FINIS.",
        {
            "SELANIO.": r"^SEL[A-Za-z1]{3,6} ?[.;:,]$",
            "SILLENIA.": r"^S[I1][L1][A-Za-z1]{4,5} ?[.;:,]$",
        },
        [r"^DI[AÁ]LOGO$", r"^«? ?ENTRE( .*LA[NX]IO\.?( [IVXLC]+)?)?$"],
    )
    assert text == (
        "SELANIO. Con grandísimo deseo he vivido, discreta y hermosa Señora mia; "
        "¡Dichoso por cierto!\n\n"
        "SILLENIA. Un poco más blanda la mano.\n\n"
        "SELANIO. Él guarde tanta hermosura."
    )


def test_wikitext_to_text_keeps_content_of_formatting_templates() -> None:
    wikitext = (
        "{{Encabezado|título=[[La Bucólica]]|autor=Virgilio|traductor=Fray Luis}}\n"
        "{{t2|Prólogo}}\n{{bc|<poem>\nTú, Títiro, a la sombra descansando\n"
        "desta tendida haya</poem>}}\n{{c|*****}}\n"
        "{{Pt|JUAN:|\n  ¡Bella ciudad!}}\n{{Vers|1|5|align=left}} Señor don Diego\n"
        "{{Brecha|1em}}Ándeme yo caliente\n{{DP-100}}"
    )
    assert wikitext_to_text(wikitext) == (
        "Prólogo\n\nTú, Títiro, a la sombra descansando\ndesta tendida haya\n\n"
        "JUAN:\n¡Bella ciudad!\nSeñor don Diego\nÁndeme yo caliente"
    )
