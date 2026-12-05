import unittest
from textclean import (EOT, clean, is_list_page, is_repetitive, normalize_whitespace, reject_reason,
                       strip_category_tail, strip_reference_sections)

BODY_TR = ("Ankara, Türkiye'nin başkentidir. Şehir, İç Anadolu Bölgesi'nde yer alır.\n"
           "Nüfusu yaklaşık beş milyondur ve ülkenin ikinci büyük şehridir.")
BODY_EN = ("Ankara is the capital of Turkey. It is located in Central Anatolia.\n"
           "With a population of about five million, it is the second largest city.")

def year_page(n_lines):
    """A page like Wikipedia's year articles: every line starts with a year."""
    return "\n".join(f"{1900 + n} - Something happened that year, and this line tells what it was."
                     for n in range(n_lines))


class TestStripReferenceSections(unittest.TestCase):
    def test_cuts_at_kaynakca(self):
        text = BODY_TR + "\n\nKaynakça\n\nDış bağlantılar\n Resmî site"
        self.assertEqual(strip_reference_sections(text).strip(), BODY_TR)

    def test_cuts_at_kaynaklar(self):
        text = BODY_TR + "\n\nKaynaklar\n\nYılmaz, A. (1999). Ankara Tarihi."
        self.assertEqual(strip_reference_sections(text).strip(), BODY_TR)

    def test_cuts_at_references(self):
        text = BODY_EN + "\n\n  References  \n\nSmith, J. (2001). A History of Ankara."
        self.assertEqual(strip_reference_sections(text).strip(), BODY_EN)

    def test_no_heading_unchanged(self):
        self.assertEqual(strip_reference_sections(BODY_EN), BODY_EN)

    def test_word_in_sentence_not_cut(self):
        text = "The book contains many references to the city.\n" + BODY_EN
        self.assertEqual(strip_reference_sections(text), text)

    def test_clean_strips_reference_section(self):
        text = BODY_TR + "\n\nKaynakça\nKaynak bir\nKaynak iki"
        self.assertEqual(clean(text), BODY_TR)


class TestStripCategoryTail(unittest.TestCase):
    def test_category_lines_at_the_end_are_cut(self):
        text = BODY_EN + "\nCapitals in Asia\n1923 establishments"
        self.assertEqual(strip_category_tail(text), BODY_EN)

    def test_one_short_last_line_is_kept(self):
        # one short line alone is not taken for a category list: the cut needs at least two
        text = BODY_EN + "\nAnkara today"
        self.assertEqual(strip_category_tail(text), text)

    def test_blank_line_stops_the_cut(self):
        # only the lines below the last empty line are cut: "Capitals in Asia" and the empty line stay
        text = BODY_EN + "\nCapitals in Asia\n\nCities in Turkey\n1923 establishments"
        self.assertEqual(strip_category_tail(text), BODY_EN + "\nCapitals in Asia\n")

    def test_clean_strips_category_tail(self):
        self.assertEqual(clean(BODY_TR + "\nTürkiye'nin başkentleri\nAnkara"), BODY_TR)


class TestLeadingPunct(unittest.TestCase):
    def test_clean_removes_punctuation_after_open_parenthesis(self):
        # a template was removed from inside the parentheses and left its separator behind
        self.assertEqual(clean("Atatürk (; d. 1881) bir askerdir."), "Atatürk (d. 1881) bir askerdir.")


class TestNormalizeWhitespace(unittest.TestCase):
    def test_double_space(self):
        self.assertEqual(normalize_whitespace("Adjei-Yeboah  was"), "Adjei-Yeboah was")

    def test_list_bullet_leftovers(self):
        # Wikipedia list items lost their "*" and kept the space after it
        text = "Eserleri \n\n Rûh ve Bekâ-yı Rûh\n Dini Dersler"
        self.assertEqual(normalize_whitespace(text), "Eserleri\n\nRûh ve Bekâ-yı Rûh\nDini Dersler")

    def test_nbsp_and_tab(self):
        self.assertEqual(normalize_whitespace("14\u00a0g/kg\tve"), "14 g/kg ve")

    def test_zero_width(self):
        self.assertEqual(normalize_whitespace("tarihleri \u200b\u200barasında"), "tarihleri arasında")

    def test_blank_lines(self):
        # lines with only spaces or tabs become empty, then at most one empty line is left
        self.assertEqual(normalize_whitespace("Bir.\n \n\t\n\nİki."), "Bir.\n\nİki.")

    def test_paragraphs_kept(self):
        text = BODY_TR + "\n\n" + BODY_EN
        self.assertEqual(normalize_whitespace(text), text)

    def test_clean_after_cuts(self):
        # removing the empty parentheses leaves two spaces; clean() runs the rule last
        self.assertEqual(clean("Ankara  ( ; , )  şehri."), "Ankara şehri.")


class TestIsListPage(unittest.TestCase):
    def test_year_page(self):
        self.assertTrue(is_list_page(year_page(10)))

    def test_fewer_than_ten_lines_is_never_a_list(self):
        # LIST_MIN_LINES is 10: the same page with 9 lines is too short to judge
        self.assertFalse(is_list_page(year_page(9)))

    def test_prose_with_one_year_line(self):
        # 1 of 10 lines starts with a year: 10% is under LIST_RATIO (40%)
        text = "\n".join(["1923 was the year the republic was founded."] + ["Ankara is the capital of Turkey."] * 9)
        self.assertFalse(is_list_page(text))


class TestIsRepetitive(unittest.TestCase):
    def test_normal_text_kept(self):
        self.assertFalse(is_repetitive(BODY_TR + "\n" + BODY_EN))

    def test_repeated_short_lines(self):
        # 3 of 6 lines are copies -> 50% > 30%
        text = "\n".join([BODY_EN] + ["Share", "Read more"] * 2 + ["Share"])
        self.assertTrue(is_repetitive(text))

    def test_one_long_paragraph_copied(self):
        # 1 of 3 lines is a copy: 33% is already above the 30% line limit, so the line rule decides here
        para = "This paragraph was pasted twice by the site template, which happens a lot on the web."
        self.assertTrue(is_repetitive("Short intro.\n" + para + "\n" + para))

    def test_one_long_copy_among_short_lines(self):
        # 1 of 6 lines is a copy (17% < 30%), but it holds 45% of the characters (> 20%): the character rule decides
        para = "This paragraph was pasted twice by the site template, which happens a lot on the web."
        self.assertTrue(is_repetitive("\n".join(["One.", "Two.", "Three.", "Four.", para, para])))

    def test_blank_lines_ignored(self):
        self.assertFalse(is_repetitive(BODY_TR + "\n\n\n\n" + BODY_EN))

    def test_empty(self):
        self.assertFalse(is_repetitive(""))


class TestRejectReason(unittest.TestCase):
    def test_short(self):
        self.assertEqual(reject_reason("Kısa bir sayfa."), "short")

    def test_length_limit(self):
        # MIN_CHARS is 500: 499 characters are too short, exactly 500 are kept
        text = "Ankara is the capital of Turkey. " * 16      # one line of 528 characters
        self.assertEqual(reject_reason(text[:499]), "short")
        self.assertIsNone(reject_reason(text[:500]))

    def test_kept(self):
        # long enough (> MIN_CHARS) and every line is different
        text = "\n".join(f"Part {n}: " + BODY_EN.replace("\n", " ") for n in ("one", "two", "three", "four"))
        self.assertIsNone(reject_reason(text))

    def test_copied_text_rejected(self):
        self.assertEqual(reject_reason((BODY_EN + "\n") * 4), "repetitive")

    def test_list_page_rejected(self):
        self.assertEqual(reject_reason(year_page(10)), "list")     # 699 characters, so not "short"

    def test_clean_removes_eot(self):
        self.assertNotIn(EOT, clean("Bir" + EOT + "iki"))


if __name__ == "__main__":
    unittest.main()
