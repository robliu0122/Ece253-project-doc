#!/usr/bin/env python3
"""Generate the 12 printable ECE 253 document PDFs, line-exact ground-truth texts,
and data/printed_pages/SOURCES.md.

Layout specification (US Letter, 8.5 x 11 in):
- Single column, plain serif font (Times-Roman; Times-Bold for the title line).
- Margins: 0.85 in on all sides (>= 0.75 in so page edges contrast cleanly against
  a darker background).
- Content: Title line (16 pt bold) followed by three body blocks at 10 pt, 12 pt,
  and 16 pt.
- Small doc ID (8 pt) printed in the bottom-right corner and omitted from
  data/page_text/Dxx.txt.

Line wrapping is computed deterministically via reportlab.pdfbase.pdfmetrics so
the line breaks written to data/page_text/Dxx.txt match the printed PDF
character-for-character.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen import canvas


REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "data" / "printed_pages"
GT_DIR = REPO_ROOT / "data" / "page_text"
SOURCES_MD = DOCS_DIR / "SOURCES.md"

PAGE_W, PAGE_H = letter  # 612 x 792 pt
MARGIN_X = 0.85 * inch   # 61.2 pt
MARGIN_TOP = 0.85 * inch
MARGIN_BOTTOM = 0.85 * inch
TEXT_WIDTH = PAGE_W - 2 * MARGIN_X

TITLE_FONT = "Times-Bold"
TITLE_SIZE = 16
TITLE_LEADING = 21

BODY_FONT = "Times-Roman"
BLOCK_SPECS = [
    (10, 13.5),  # Block 1: 10 pt
    (12, 16.0),  # Block 2: 12 pt
    (16, 21.0),  # Block 3: 16 pt
]
BLOCK_GAP = 14.0


@dataclass(frozen=True)
class DocumentSpec:
    doc_id: str
    owner: str
    split: str
    title: str
    wiki_title: str
    revid: int
    timestamp: str
    license: str
    blocks: tuple[str, str, str]


DOCUMENTS: list[DocumentSpec] = [
    DocumentSpec(
        doc_id="D01",
        owner="ian",
        split="dev",
        title="Camera Obscura",
        wiki_title="Camera obscura",
        revid=1383785859,
        timestamp="2026-11-04T21:25:21Z",
        license="CC BY-SA 4.0",
        blocks=(
            (
                "A camera obscura (plural: camerae obscurae or camera obscuras; from Latin "
                "camera obscura, meaning 'dark chamber') is the natural phenomenon in which "
                "light passing through the small hole of a dark chamber or box will project "
                "an image of a scene outside the chamber (box) onto the surface opposite to "
                "the hole, resulting in an inverted (upside down) and reversed (left to right) "
                "projection of the view outside. The image (or the principle of its projection) "
                'of a lensless camera obscura is also referred to as a "pinhole image".'
            ),
            (
                "Camera obscura refers to analogous constructions such as a darkened room, "
                "box or tent in which an exterior image is projected inside or onto a "
                "translucent screen viewed from outside. Camera obscuras with a lens in the "
                "opening have been used since the second half of the 16th century and became "
                "popular as aids for drawing and painting. The technology was developed "
                "further into the photographic camera in the first half of the 19th century, "
                "when camera obscura boxes were used to expose light-sensitive materials to "
                "the projected image."
            ),
            (
                "The camera obscura was used to study eclipses without the risk of damaging "
                "the eyes by looking directly into the Sun. As a drawing aid, it allowed "
                "tracing the projected image to produce a highly accurate representation, "
                "and was especially appreciated as an easy way to achieve proper graphical "
                "perspective. Before the term camera obscura was first used in 1604, other "
                "terms were used to refer to the devices: cubiculum obscurum, cubiculum "
                "tenebricosum, conclave obscurum, and locus obscurus."
            ),
        ),
    ),
    DocumentSpec(
        doc_id="D02",
        owner="ian",
        split="dev",
        title="Golden Gate Bridge",
        wiki_title="Golden Gate Bridge",
        revid=1388729231,
        timestamp="2026-11-29T20:10:13Z",
        license="CC BY-SA 4.0",
        blocks=(
            (
                "The San Francisco Golden Gate Bridge is a suspension bridge spanning the "
                "Golden Gate, the one-mile-wide (1.6 km) strait connecting San Francisco Bay "
                "and the Pacific Ocean in California, United States. The structure links San "
                "Francisco - the northern tip of the San Francisco Peninsula - to Marin "
                "County, carrying both U.S. Route 101 and California State Route 1 across "
                "the strait. It also carries pedestrian and bicycle traffic, and is "
                "designated as part of U.S. Bicycle Route 95. Recognized by the American "
                "Society of Civil Engineers as one of the Wonders of the Modern World, the "
                "bridge is one of the most internationally recognized symbols of San "
                "Francisco and California."
            ),
            (
                "The idea of a fixed link between San Francisco and Marin had gained "
                "increasing popularity during the late 19th century, but it was not until "
                "the early 20th century that such a link became feasible. Joseph Strauss "
                "served as chief engineer for the project, with Leon Moisseiff, Irving "
                "Morrow and Charles Ellis making significant contributions to its design. "
                "The bridge opened to the public on May 27, 1937, and has undergone various "
                "retrofits and other improvement projects in the decades since."
            ),
            (
                "The Golden Gate Bridge is described in Frommer's travel guide as "
                '"possibly the most beautiful, certainly the most photographed, bridge in '
                'the world". At the time of its opening in 1937, it was both the longest '
                "and the tallest suspension bridge in the world, titles it held until it was "
                "overtaken by the 1964 Verrazzano-Narrows Bridge and the 1998 Akashi Kaikyo "
                "Bridge, respectively. Its main span is 4,200 feet (1,280 m) and its total "
                "height is 746 feet (227 m)."
            ),
        ),
    ),
    DocumentSpec(
        doc_id="D03",
        owner="ian",
        split="test",
        title="Voyager 1",
        wiki_title="Voyager 1",
        revid=1388745830,
        timestamp="2026-11-29T22:15:55Z",
        license="CC BY-SA 4.0",
        blocks=(
            (
                "Voyager 1 is a space probe launched by NASA on September 5, 1977, as part "
                "of the Voyager program, to study the outer Solar System and the "
                "interstellar space beyond the Sun's heliosphere. At a distance of 173.02 AU "
                "(25.9 billion km; 16.1 billion mi) as of November 2026, it is the most "
                "distant human-made object from Earth. It was launched 16 days after its "
                "twin, Voyager 2. It communicates through the NASA Deep Space Network (DSN) "
                "to receive routine commands and to transmit data to Earth. Real-time "
                "distance and velocity data are provided by NASA and JPL."
            ),
            (
                "As part of the Voyager program and like its sister craft Voyager 2, the "
                "spacecraft's extended mission is to locate and study the regions and "
                "boundaries of the outer heliosphere and to begin exploring the interstellar "
                "medium. Voyager 1 crossed the heliopause and entered interstellar space on "
                "August 25, 2012, making it the first spacecraft to do so. Two years later, "
                "Voyager 1 began experiencing a third wave of coronal mass ejections from "
                "the Sun that continued to at least December 15, 2014, further confirming "
                "that the probe is in interstellar space."
            ),
            (
                "In 2017, the Voyager team successfully fired the spacecraft's trajectory "
                "correction maneuver (TCM) thrusters for the first time since 1980, enabling "
                "the mission to be extended by two to three years. As of 2026, two "
                "instruments are operational and returning data: the Plasma Wave Subsystem "
                "and magnetometer. Its radioisotope thermoelectric generators (RTGs) may "
                "supply enough electric power to return engineering data until 2036."
            ),
        ),
    ),
    DocumentSpec(
        doc_id="D04",
        owner="ian",
        split="test",
        title="Hoover Dam",
        wiki_title="Hoover Dam",
        revid=1377555785,
        timestamp="2026-09-30T00:18:51Z",
        license="CC BY-SA 4.0",
        blocks=(
            (
                "The Hoover Dam is a concrete arch-gravity dam in the Black Canyon of the "
                "Colorado River, on the boundary between the U.S. states of Nevada and "
                "Arizona. Constructed between 1931 and 1936, during the Great Depression, "
                "it was dedicated on September 30, 1935, by President Franklin D. Roosevelt. "
                "Its construction was the result of a massive effort involving thousands of "
                "workers, and cost over 96 lives. Bills passed by Congress during its "
                "construction referred to it as Hoover Dam (after President Herbert Hoover), "
                "but the Roosevelt administration named it Boulder Dam. In 1947, Congress "
                "reinstated the name Hoover Dam."
            ),
            (
                "Since about 1900, the Black Canyon and nearby Boulder Canyon had been "
                "investigated for their potential to support a dam that would control "
                "floods, provide irrigation water, and produce hydroelectric power. In 1928, "
                "Congress authorized the project. The winning bid to build the dam was "
                "submitted by a consortium named Six Companies, Inc., which began "
                "construction in early 1931. Such a large concrete structure had never been "
                "built before, and some of the techniques used were unproven. The torrid "
                "summer weather and lack of facilities near the site also presented "
                "difficulties. Nevertheless, the dam was turned over to the federal "
                "government on March 1, 1936, more than two years ahead of schedule."
            ),
            (
                "Hoover Dam impounds Lake Mead and is located near Boulder City, Nevada, a "
                "municipality originally constructed for workers on the construction "
                "project, about 30 mi (48 km) southeast of Las Vegas, Nevada. The dam's "
                "generators provide power for public and private utilities in Nevada, "
                "Arizona, and California. Hoover Dam is a major tourist attraction, with 7 "
                "million tourists a year. U.S. Route 93 (US 93) ran along the dam's crest "
                "until October 2010, when the Hoover Dam Bypass opened."
            ),
        ),
    ),
    DocumentSpec(
        doc_id="D05",
        owner="tianyu",
        split="dev",
        title="Hubble Space Telescope",
        wiki_title="Hubble Space Telescope",
        revid=1388841781,
        timestamp="2026-11-30T11:38:32Z",
        license="CC BY-SA 4.0",
        blocks=(
            (
                "The Hubble Space Telescope (HST or Hubble) is a space telescope that was "
                "launched into low Earth orbit in 1990 on STS-31 and remains in operation. "
                "It is regarded as one of the largest and most versatile space telescopes, "
                "renowned as a vital research tool and as a public relations boon for "
                "astronomy. The Hubble Space Telescope is named after astronomer Edwin "
                "Hubble and is one of NASA's Great Observatories. The Space Telescope "
                "Science Institute (STScI) selects Hubble's targets and processes the "
                "resulting data, while the Goddard Space Flight Center (GSFC) controls the "
                "spacecraft."
            ),
            (
                "Hubble features a 2.4 m (7 ft 10 in) mirror, and its five main instruments "
                "observe in the ultraviolet, visible, and near-infrared regions of the "
                "electromagnetic spectrum. Hubble's orbit outside the distortion of Earth's "
                "atmosphere allows it to capture extremely high-resolution images with "
                "substantially lower background light than ground-based telescopes. The "
                "Hubble Space Telescope was funded and built in the 1970s by NASA with "
                "contributions from the European Space Agency. Its intended launch was in "
                "1983, but the project was beset by technical delays, budget problems, and "
                "the 1986 Challenger disaster."
            ),
            (
                "Hubble is the visible light telescope in NASA's Great Observatories "
                "program; other parts of the spectrum are covered by the Compton Gamma Ray "
                "Observatory, the Chandra X-ray Observatory, and the Spitzer Space "
                "Telescope (which covers the infrared bands). The mid-IR-to-visible band "
                "successors to the Hubble telescope are the James Webb Space Telescope "
                "(JWST), launched on December 25, 2021, and the Nancy Grace Roman Space "
                "Telescope, launched on August 30, 2026."
            ),
        ),
    ),
    DocumentSpec(
        doc_id="D06",
        owner="tianyu",
        split="dev",
        title="Mariana Trench",
        wiki_title="Mariana Trench",
        revid=1388849049,
        timestamp="2026-11-30T13:03:04Z",
        license="CC BY-SA 4.0",
        blocks=(
            (
                "The Mariana Trench is the deepest oceanic trench on Earth, located in the "
                "western Pacific Ocean, about 200 kilometers (124 mi) east of the Mariana "
                "Islands. It is crescent-shaped and measures about 2,550 km (1,580 mi) in "
                "length and 69 km (43 mi) in width. The maximum known depth is 10,935 +/- 6 "
                "meters (35,876 +/- 20 ft; 5,979.3 +/- 3.3 fathoms; 6.7947 +/- 0.0037 mi) at "
                "the southern end of a small slot-shaped valley in its floor known as the "
                "Challenger Deep. This makes the deepest point of the trench more than 2 km "
                "(1.2 mi) farther from sea level than the peak of Mount Everest."
            ),
            (
                "At the bottom of the trench the water column above exerts a pressure of "
                "111 MPa (16,100 psi), approximately 1,100 times the standard atmospheric "
                "pressure at sea level or eight tons per square inch. The temperature at "
                "the bottom is 1 to 4 degrees C (34 to 39 degrees F). In 2009, the United "
                "States established the Mariana Trench Marine National Monument from the "
                "parts of the Mariana Trench that are inside the exclusive economic zone "
                "(EEZ) of the United States. This does not include the Challenger Deep, "
                "which lies inside the EEZ of the Federated States of Micronesia."
            ),
            (
                "Single-celled organisms called monothalamea have been found in the trench "
                "at a record depth of 10.6 km (35,000 ft; 6.6 mi) below the sea surface by "
                "researchers from the Scripps Institution of Oceanography. Data has also "
                "suggested that microbial life forms thrive within the trench, enduring "
                "extreme hydrostatic pressure and near-freezing darkness far below the "
                "ocean's sunlit surface layer."
            ),
        ),
    ),
    DocumentSpec(
        doc_id="D07",
        owner="tianyu",
        split="test",
        title="Eiffel Tower",
        wiki_title="Eiffel Tower",
        revid=1388342093,
        timestamp="2026-11-27T18:53:37Z",
        license="CC BY-SA 4.0",
        blocks=(
            (
                "The Eiffel Tower (French: Tour Eiffel) is a lattice tower on the Champ de "
                "Mars in Paris, France. It is named after the engineer Gustave Eiffel, "
                "whose company designed and built the tower from 1887 to 1889. Locally "
                'nicknamed "La dame de fer" (French for "Iron Lady") for its use of '
                "wrought iron, it was constructed as the centrepiece of the 1889 World's "
                "Fair, and to crown the centennial anniversary of the French Revolution. "
                "The tower received 5,889,000 visitors in 2022, and 6.91 million people "
                "ascended it in 2015. It was designated a monument historique in 1964, and "
                "was named part of a UNESCO World Heritage Site in 1991."
            ),
            (
                "The tower is 330 metres (1,083 ft) tall, about the same height as an "
                "81-storey building, and the tallest structure in Paris. Its base is "
                "square, measuring 125 metres (410 ft) on each side. During its "
                "construction, the Eiffel Tower surpassed the Washington Monument to become "
                "by far the tallest human-made structure in the world, a title it held for "
                "41 years until the Chrysler Building in New York City was finished in 1930. "
                "Due to the addition of a broadcasting aerial in 1957, it is now taller "
                "than the Chrysler Building by 11 metres (36 ft)."
            ),
            (
                "The tower has three levels for visitors, with restaurants on the first and "
                "second levels. The top level's upper platform is 276 m (906 ft) above the "
                "ground - the highest public observation deck in the European Union. "
                "Tickets can be purchased to ascend by stairs or lift to the first and "
                "second levels. The climb from ground level to the first level is over 300 "
                "steps, making the entire ascent to the second level a 600-step climb."
            ),
        ),
    ),
    DocumentSpec(
        doc_id="D08",
        owner="tianyu",
        split="test",
        title="Enigma Machine",
        wiki_title="Enigma machine",
        revid=1384754943,
        timestamp="2026-11-09T23:47:10Z",
        license="CC BY-SA 4.0",
        blocks=(
            (
                "The Enigma machine is a cipher device developed and used in the early- to "
                "mid-20th century to protect commercial, diplomatic, and military "
                "communication. It was employed extensively by Nazi Germany during World "
                "War II, in all branches of the German military. The Enigma has an "
                "electromechanical rotor mechanism that scrambles the 26 letters of the "
                "Latin alphabet. In typical use, one person enters text on the Enigma's "
                "keyboard and another person writes down which of the 26 lights above the "
                "keyboard illuminated at each key press. Entering ciphertext transforms it "
                "back into readable plaintext."
            ),
            (
                "For the system to be bidirectional, the receiving station would have to "
                "know and use the exact settings employed by the transmitting station to "
                "decrypt a message. This consisted of a series of initial settings that "
                "were generally changed daily, based on secret key lists distributed in "
                "advance. To complicate this, operators would choose random settings of the "
                'rotors, say "GTZ", and then use the day settings to encode that key and '
                "send it. They would then change the rotors to those chosen settings and "
                "send the rest of the message, normally typing the three letters twice for "
                "a total of six characters."
            ),
            (
                "Despite the seeming difficulty in decrypting its messages, Enigma "
                "contained a number of design issues that left patterns in the cyphertext. "
                "Poland first solved the machine as early as December 1932 and was able to "
                "read messages prior to and into the war. Poland's sharing of their "
                "achievements enabled the Allies to exploit Enigma-enciphered messages as "
                "a major source of intelligence throughout the war."
            ),
        ),
    ),
    DocumentSpec(
        doc_id="D09",
        owner="rob",
        split="dev",
        title="Apollo 11",
        wiki_title="Apollo 11",
        revid=1388242439,
        timestamp="2026-11-27T06:25:47Z",
        license="CC BY-SA 4.0",
        blocks=(
            (
                "Apollo 11 (July 16-24, 1969) was the American spaceflight that first "
                "landed humans on the Moon, and the fifth crewed mission of NASA's Apollo "
                "program. The mission was crewed by Commander Neil Armstrong, Command "
                'Module Pilot Michael Collins, and Lunar Module Pilot Edwin "Buzz" Aldrin. '
                "Launched atop a Saturn V rocket from Kennedy Space Center in Florida on "
                "July 16 at 13:32 UTC, the Apollo spacecraft consisted of three parts: the "
                "command module (CM), the service module (SM), and the Lunar Module (LM). "
                "After a three-day transit, Armstrong and Aldrin landed in the Sea of "
                "Tranquility on July 20 at 20:17 UTC."
            ),
            (
                "Apollo 11 was the culmination of the Space Race, a geopolitical "
                "competition between the United States and the Soviet Union rooted in Cold "
                "War rivalry. It fulfilled a national goal set by President John F. Kennedy "
                "in May 1961, who had challenged the United States to land a man on the "
                "Moon and return him safely before the end of the decade. The program "
                "overcame a severe setback with the fatal Apollo 1 launchpad fire in "
                "January 1967 and drew on technologies developed through the preceding "
                "Mercury and Gemini programs. Armstrong and Aldrin collected 21.5 kg "
                "(47.5 lb) of lunar material and returned to Earth on July 24."
            ),
            (
                "Armstrong's moonwalk was broadcast live to an estimated 600 million "
                "viewers, roughly one-fifth of the world's population, making it among the "
                "most-watched television events in history. Stepping onto the lunar "
                """surface, Armstrong declared: "That's one small step for [a] man, one """
                'giant leap for mankind." The command module Columbia is preserved at the '
                "National Air and Space Museum in Washington, D.C."
            ),
        ),
    ),
    DocumentSpec(
        doc_id="D10",
        owner="rob",
        split="dev",
        title="Mount Everest",
        wiki_title="Mount Everest",
        revid=1388034684,
        timestamp="2026-11-26T11:13:22Z",
        license="CC BY-SA 4.0",
        blocks=(
            (
                "Mount Everest (known in Nepali as Sagarmatha, in Sherpa as Chamolangma, "
                "and in Tibetan as Jomolangma) is the highest mountain on Earth above sea "
                "level. It lies in the Mahalangur Himal sub-range of the Himalayas and "
                "marks part of the China-Nepal border at its summit. Its height was most "
                "recently measured in 2020 through a joint survey by Nepalese and Chinese "
                "authorities as 8,848.86 m (29,031.7 ft). As of May 2024, 340 people have "
                "died on Everest, and over 200 bodies remain on the mountain due to the "
                "dangerous conditions."
            ),
            (
                "Climbers typically ascend only part of Mount Everest's elevation, as the "
                "mountain's full elevation is measured from the geoid, which approximates "
                "sea level. The closest sea to Mount Everest's summit is the Bay of Bengal, "
                "almost 700 km (430 mi) away. Climbers usually begin their ascent from base "
                "camps above 5,000 m (16,404 ft). On the Tibetan side, most climbers drive "
                "directly to the North Base Camp. On the Nepalese side, climbers generally "
                "fly into Kathmandu, then Lukla, and trek to the South Base Camp, making "
                "the climb from Lukla to the summit about 6,000 m (20,000 ft) in elevation "
                "gain."
            ),
            (
                "After the first reconnaissance expedition by the British in 1921 reached "
                "7,000 m (22,966 ft) on the North Col, the 1922 expedition marked the first "
                "time a human had climbed above 8,000 m (26,247 ft). Tenzing Norgay and "
                "Edmund Hillary made the first documented ascent of Everest in 1953, using "
                "the Southeast Ridge route. A Chinese team made the first reported ascent "
                "from the North Ridge on 25 May 1960."
            ),
        ),
    ),
    DocumentSpec(
        doc_id="D11",
        owner="rob",
        split="test",
        title="Panama Canal",
        wiki_title="Panama Canal",
        revid=1388474923,
        timestamp="2026-11-28T09:19:03Z",
        license="CC BY-SA 4.0",
        blocks=(
            (
                "The Panama Canal (Spanish: Canal de Panama) is an artificial 82-kilometer "
                "(51-mile) waterway in Panama that connects the Caribbean Sea in the "
                "Atlantic Ocean with the Pacific Ocean. Locks at each end lift ships up to "
                "Gatun Lake, an artificial fresh water lake 26 meters (85 ft) above sea "
                "level, and lower them at the other end. The original locks are 33.5 meters "
                "(110 ft) wide and allow the passage of Panamax ships. A third, wider lane "
                "of locks was constructed between September 2007 and May 2016 and began "
                "commercial operation on 26 June 2016. An average of 200,000,000 litres "
                "(52 million US gallons) of fresh water is used in a single passing."
            ),
            (
                "Colombia, France, and later the United States controlled the territory "
                "surrounding the canal during construction. France began work on the canal "
                "in 1881, but stopped in 1889 because of engineering problems and a high "
                "worker mortality rate. The US took over the project in 1904 and opened the "
                "canal on 15 August 1914. The US continued to control the Panama Canal Zone "
                "until the Torrijos-Carter Treaties provided for its handover to Panama in "
                "1977, and the Panamanian government took full control in 1999."
            ),
            (
                "Annual traffic has risen from about 1,000 ships in 1914 to 14,702 vessels "
                "in 2008, for a total of 333.7 million PC/UMS tons. By 2012, more than "
                "815,000 vessels had passed through the canal. In 2017, it took ships an "
                "average of 11.38 hours to pass between the canal's two outer locks. The "
                "American Society of Civil Engineers ranked it one of the Seven Wonders of "
                "the Modern World."
            ),
        ),
    ),
    DocumentSpec(
        doc_id="D12",
        owner="rob",
        split="test",
        title="Suez Canal",
        wiki_title="Suez Canal",
        revid=1388906050,
        timestamp="2026-11-30T20:47:39Z",
        license="CC BY-SA 4.0",
        blocks=(
            (
                "The Suez Canal is an artificial sea-level waterway in Egypt, connecting "
                "the Mediterranean Sea to the Red Sea through the Isthmus of Suez and "
                "dividing Africa and Asia. Opened in 1869, the 193.3-kilometre (120.1-mile) "
                "canal is a key trade route between Europe and Asia; in 2021, more than "
                "20,600 vessels traversed the canal, an average of 56 per day. Extending "
                "from Port Said to Port Tewfik at Suez, it shrinks the journey from the "
                "Arabian Sea to London by about 8,900 km (5,500 mi) to 10 days at 20 knots "
                "(37 km/h; 23 mph) or 8 days at 24 knots (44 km/h; 28 mph)."
            ),
            (
                "In 1858, French diplomat Ferdinand de Lesseps formed the Compagnie de "
                "Suez to build the canal. Construction began the following year, and the "
                "canal opened on 17 November 1869 as a single-lane waterway with passing "
                "locations in the Ballah Bypass and the Great Bitter Lake. It was designed "
                "by Alois Negrelli without locks; seawater flows freely through it. "
                "European shareholders owned the concessionary company until 1956, when "
                "President Gamal Abdel Nasser nationalised it, leading to the monthlong "
                "Suez Crisis. Today it is operated by the Suez Canal Authority."
            ),
            (
                'Under the Convention of Constantinople, the canal may be used "in time of '
                "war as in time of peace, by every vessel of commerce or of war, without "
                'distinction of flag." Egypt closed the canal from 1967 until 1975. In '
                "2016, expansion widened the Ballah Bypass for 35 km (22 mi), nearly "
                "doubling daily capacity from 49 to 97 ships in a US$9 billion project."
            ),
        ),
    ),
]


def wrap_paragraph(text: str, font_name: str, font_size: float, max_width: float) -> list[str]:
    """Greedy word-wrap using exact ReportLab font metrics."""
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if pdfmetrics.stringWidth(candidate, font_name, font_size) <= max_width:
            current = candidate
        else:
            if not current:
                raise ValueError(f"Single word exceeds line width: {word!r}")
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def render_document(doc: DocumentSpec) -> dict:
    """Render one US Letter PDF and write its line-exact ground-truth text file."""
    for idx, text in enumerate((doc.title, *doc.blocks)):
        bad = [ch for ch in text if ord(ch) >= 128]
        if bad:
            raise ValueError(f"{doc.doc_id} block {idx} has non-ASCII chars: {bad}")

    title_lines = wrap_paragraph(doc.title, TITLE_FONT, TITLE_SIZE, TEXT_WIDTH)
    wrapped_blocks: list[tuple[int, float, list[str]]] = []
    for text, (size, leading) in zip(doc.blocks, BLOCK_SPECS):
        wrapped_blocks.append((size, leading, wrap_paragraph(text, BODY_FONT, size, TEXT_WIDTH)))

    pdf_path = DOCS_DIR / f"{doc.doc_id}.pdf"
    gt_path = GT_DIR / f"{doc.doc_id}.txt"

    c = canvas.Canvas(str(pdf_path), pagesize=letter)
    c.setTitle(f"{doc.doc_id} - {doc.title}")
    c.setAuthor("ECE 253 Group 17")
    c.setFillColorRGB(0, 0, 0)

    y = PAGE_H - MARGIN_TOP

    # Draw title
    c.setFont(TITLE_FONT, TITLE_SIZE)
    for line in title_lines:
        y -= TITLE_SIZE
        c.drawString(MARGIN_X, y, line)
        y -= (TITLE_LEADING - TITLE_SIZE)
    y -= BLOCK_GAP

    # Draw three body blocks at 10 pt, 12 pt, 16 pt
    for size, leading, lines in wrapped_blocks:
        c.setFont(BODY_FONT, size)
        for line in lines:
            y -= size
            if y < MARGIN_BOTTOM:
                raise RuntimeError(
                    f"{doc.doc_id} ({doc.title}) overflowed single page: y={y:.1f} < {MARGIN_BOTTOM:.1f}"
                )
            c.drawString(MARGIN_X, y, line)
            y -= (leading - size)
        y -= BLOCK_GAP

    # Small corner doc ID (excluded from page_text/Dxx.txt)
    c.setFont(BODY_FONT, 8)
    c.drawRightString(PAGE_W - 0.50 * inch, 0.45 * inch, doc.doc_id)

    c.showPage()
    c.save()

    # Write line-exact ground-truth text (no doc ID)
    nl = chr(10)
    gt_sections = [nl.join(title_lines)] + [nl.join(lines) for _, _, lines in wrapped_blocks]
    gt_text = (nl + nl).join(gt_sections) + nl
    gt_path.write_text(gt_text, encoding="utf-8")

    words = len(gt_text.split())
    n_chars = len(" ".join(gt_text.split()))
    n_digits = sum(ch.isdigit() for ch in gt_text)
    bottom_margin_in = (y + BLOCK_GAP) / inch
    return {
        "doc_id": doc.doc_id,
        "owner": doc.owner,
        "split": doc.split,
        "title": doc.title,
        "wiki_title": doc.wiki_title,
        "revid": doc.revid,
        "timestamp": doc.timestamp,
        "license": doc.license,
        "url": f"https://en.wikipedia.org/w/index.php?title={doc.wiki_title.replace(' ', '_')}&oldid={doc.revid}",
        "font_sizes": "16pt title; 10pt, 12pt, 16pt body",
        "words": words,
        "n_chars": n_chars,
        "n_digits": n_digits,
        "bottom_clearance_in": round(bottom_margin_in, 2),
        "pdf_file": f"data/printed_pages/{doc.doc_id}.pdf",
        "page_text_file": f"data/page_text/{doc.doc_id}.txt",
    }


def write_sources_md(records: Sequence[dict]) -> None:
    lines = [
        "# Document Sources & Licenses (D01-D12)",
        "",
        "All 12 passages are adapted from English Wikipedia lead sections under the",
        "**Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)**",
        "license (`https://creativecommons.org/licenses/by-sa/4.0/`). Each passage was",
        "trimmed to ~250-350 words across three single-column blocks (10 pt, 12 pt, 16 pt)",
        "with minor ASCII normalization (straight quotes, ASCII hyphens, non-ASCII",
        "pronunciation parentheticals removed) so printed pages and reference `.txt` files",
        "match character-for-character.",
        "",
        "| Doc ID | Owner | Split | Title | Source Revision | License | Words | Digits |",
        "|---|---|---|---|---|---|---:|---:|",
    ]
    for r in records:
        lines.append(
            f"| {r['doc_id']} | {r['owner']} | {r['split']} | {r['title']} | "
            f"[Wikipedia `{r['wiki_title']}` (oldid={r['revid']}, {r['timestamp'][:10]})]({r['url']}) | "
            f"{r['license']} | {r['words']} | {r['n_digits']} |"
        )
    lines.append("")
    SOURCES_MD.write_text(chr(10).join(lines), encoding="utf-8")


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    GT_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    for doc in DOCUMENTS:
        rec = render_document(doc)
        records.append(rec)
        print(
            f"{rec['doc_id']} ({rec['owner']:6s}/{rec['split']:4s}) | "
            f"{rec['title']:24s} | words={rec['words']:3d} | chars={rec['n_chars']:4d} | "
            f"digits={rec['n_digits']:2d} | bottom_y={rec['bottom_clearance_in']:.2f} in"
        )

    write_sources_md(records)
    meta_path = DOCS_DIR / "documents_meta.json"
    meta_path.write_text(json.dumps(records, indent=2) + chr(10), encoding="utf-8")
    print(f"Wrote {len(records)} PDFs, ground-truth texts, {SOURCES_MD.relative_to(REPO_ROOT)}, and {meta_path.relative_to(REPO_ROOT)}.")


if __name__ == "__main__":
    main()
