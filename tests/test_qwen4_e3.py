"""Synthetic boundaries, aggregation units and statistical controls for E3."""
import unittest

import qwen4_corpus as corpus
import qwen4_e3 as e3
import qwen4_map as mapping
import qwen4_screen as screen
import qwen4_pilot as pilot
from qwen4_specialization import Trace


def pass_layers(width, last=False):
    result = [(layer, tuple(range(8))*width) for layer in range(39)]
    return result+[(39,tuple(range(8)))] if last else result


class OpenCorpus(unittest.TestCase):
    def test_size_and_groups(self):
        jobs = corpus.corpus()
        grouped = mapping.grouped(jobs)
        self.assertEqual(len(grouped),180)
        self.assertEqual(len({j["prompt_sha256"] for j in jobs}),300)
        for i in range(0,300,10):
            self.assertEqual([j["category"] for j in jobs[i:i+10]],mapping.CLASSES)
        self.assertEqual(sum(j["length_group"] == "medium" for j in jobs),10)
        self.assertEqual(sum(len(g) == 3 for g in grouped.values()),60)
        for items in grouped.values():
            if len(items) == 3:
                base, form, operation = items
                self.assertEqual(base["operation"],form["operation"])
                self.assertEqual(base["format"],operation["format"])
                self.assertNotEqual(base["format"],form["format"])
                self.assertNotEqual(base["operation"],operation["operation"])

    def test_duplicate_filter_reports_ids(self):
        entries = [("a","Alice returned 12 items. # comment"), ("b","Bob returned 15 items.")]
        self.assertEqual(list(corpus.conflicts(entries)),[("a","b")])

    def test_lengths_are_checked(self):
        job = corpus.corpus()[-1]
        length = dict(id=job["family_id"],v="base",kind="medium",size=1500,sha="abc")
        e3.validate_lengths([job],[length])
        self.assertEqual(job["input_tokens"],1500)
        with self.assertRaises(ValueError):
            e3.validate_lengths([job],[dict(length,size=2049)])

    def test_two_large_blocks_and_invalid_partition(self):
        empty = pass_layers(2,True)
        trace = Trace("MCT1",{},[],empty+pass_layers(13)+pass_layers(4,True)+pass_layers(1,True)*15)
        row = dict(input=2010,output=16)
        self.assertEqual(len(pilot.decode(trace,empty,row,[13,969,1024,4])),600)
        for widths in ([13,968,1025,4],[13,969,1024,3],[13,969,1024,4,1]):
            with self.assertRaises(ValueError):
                pilot.decode(trace,empty,row,widths)
        with self.assertRaises(ValueError):
            pilot.decode(trace,empty,dict(input=2050,output=16),[13,1009,1024,4])


class FrequencyMap(unittest.TestCase):
    def test_html_entry_points(self):
        template = (pilot.STUDY/"map.html.in").read_text(encoding="utf8")
        self.assertEqual(template.count("__DATA__"), 1)
        redirect = (pilot.STUDY/"map.html").read_text(encoding="utf8")
        target = "../report-data/e3/map.html"
        self.assertIn(f'content="0; url={target}"', redirect)
        self.assertIn(f'href="{target}"', redirect)
        page = (pilot.STUDY/target).read_text(encoding="utf8")
        self.assertNotIn("__DATA__", page)
        self.assertIn('"encoded": "', page)

    def test_window_boundaries_and_missing(self):
        for n in (1,8,9,32,33,64,65,128,129,159):
            row = dict(steps=n,counts=mapping.count_windows(pass_layers(1,True)*n))
            mapping.check_windows(row)
            self.assertEqual(sum(row["full"]),n*320)
            self.assertEqual(row["full"][0],n)
            self.assertEqual(sum(mapping.nsteps(row,i) for i in range(5)),n)
            self.assertEqual(mapping.family_rates([row],4) is None,n < 129)

    def test_invalid_top_eight(self):
        values = mapping.count_windows(pass_layers(1,True))
        values[0] = bytes(mapping.SIZE)
        with self.assertRaises(ValueError):
            mapping.check_windows(dict(steps=1,counts=values))

    def test_equal_variant_weights(self):
        zero = bytes(mapping.SIZE)
        one = bytes([1])+zero[1:]
        rates = mapping.family_rates([dict(full=one,steps=1),dict(full=zero,steps=159)],None)
        self.assertEqual(rates[0],.5)
        self.assertEqual(rates[1],0)

    def test_prefix_uses_only_complete_base_windows(self):
        rows = [dict(variant_id=k,steps=n,counts=mapping.count_windows(pass_layers(1,True)*n))
                for k,n in (("base",8),("format",10),("base",7))]
        n,values = mapping.prefix_stats(rows,8)
        self.assertEqual(n,1)
        self.assertEqual(values[:9],[1]*8+[0])

    def test_packed_permutation_no_carry(self):
        v = bytes([8,0,4])+bytes(mapping.SIZE-3)
        packed = int.from_bytes(v,"little")
        self.assertEqual(screen.score([packed*18, packed*18])[:3],[41472,0,10368])

    def test_adjusted_p(self):
        self.assertEqual(screen.adjust([.5,.01,.04]),[.5,.03,.06])
        self.assertTrue(all(a <= b for a,b in zip(screen.adjust([.25,.01]),screen.adjust([.25,.01],True))))

    def test_strata(self):
        jobs = [dict(j,input=135,steps=9) for j in corpus.corpus()]
        blocks = screen.blocks_for(jobs)
        self.assertEqual(len(blocks),36)
        self.assertEqual(sum(map(len,blocks)),144)
        jobs[0]["steps"] = 7
        self.assertEqual(sum(map(len,screen.blocks_for(jobs))),141)

    def test_ranking_ties(self):
        self.assertEqual(mapping.ranking([0]*256,0)[:3],[0,1,2])
        self.assertEqual(mapping.ranking([0]*256,0,list(reversed(range(256))))[:3],[255,254,253])
