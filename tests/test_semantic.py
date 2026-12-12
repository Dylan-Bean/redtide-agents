import unittest
from unittest.mock import patch
from datetime import datetime
from redtide import router, llm, workflow, web_sources, config
from redtide.trace import Trace
from redtide.citation import check_report


class Routes(unittest.TestCase):
    def test_plain_no_retrieval(self):
        with patch.object(config.LLM, "provider","mock"):
            result = workflow.run("写一首短诗",None)
        self.assertEqual(result["state"]["workflow"],"direct")
        self.assertFalse(result["trace"].tool_calls)

    def test_semantic_and_attached(self):
        ans=llm.LLMResponse(content='{"scope":"general","tool":"rag","query":"coastal bloom"}')
        with patch.object(config.LLM,"provider","deepseek"), patch.object(llm,"chat",return_value=ans):
            self.assertEqual(router.plan("why",[],[],"auto",Trace("x"))[:2],("general",["kb_search"]))
            self.assertEqual(router.plan("昨天深圳湾出现红色水体",[],[],"auto",Trace("x"))[0],"event")
            self.assertEqual(router.plan("why",[],[{}],"auto",Trace("x"))[0],"observation")

    def test_source_and_day(self):
        sample = {"url":"https://example.org/a","snippet":"study","title":"A"}
        with patch.object(web_sources,"papers",return_value=[sample]) as p, \
             patch.object(web_sources,"public_search",return_value=[]), \
             patch.object(web_sources,"news",return_value=[sample,dict(sample,url="file:///test")]):
            docs=web_sources.search("昨天赤潮",Trace("x"),now=datetime(2026,1,1))
        p.assert_called_once_with("2025-12-31赤潮")
        self.assertEqual(len(docs),1)
        self.assertFalse(docs[0]["verified_observation"])
        self.assertTrue(check_report("fact [WEB1]",{"web_evidence":docs})["provenance_ok"])
        self.assertFalse(check_report("fact [WEB2]",{"web_evidence":docs})["provenance_ok"])

    def test_no_cross_site_or_date_promotion(self):
        sample=b"Date,Species,Location\n12/12/2026,Example,Deep Bay\n"
        self.assertFalse(web_sources.afcd_records("2026-12-11 Deep Bay",sample))
        self.assertFalse(web_sources.afcd_records("2026-12-12 Mirs Bay",sample))
        self.assertEqual(len(web_sources.afcd_records("2026-12-12 deep bay",sample)),1)

    def test_afcd_historical_csv_schema(self):
        data = b'Red Tide Sighting No.,Date of Report,Date of Dissipation,Group,Species,Location,Latitude,Longitude,Coordinate System\r\n1975S0001,1975-08-06,1975-08-11,Dinoflagellates,Noctiluca scintillans,"Hap Mun Bay, Clear Water Bay, Silverstrand Bay",22.28,114.29,WGS84'
        self.assertEqual(len(web_sources.afcd_records("1975-08-06 Clear Water Bay",data)),1)
        self.assertFalse(web_sources.afcd_records("1975-08-11 Clear Water Bay",data))

    def test_literature_timeout_uses_only_sourced_abstracts(self):
        import httpx
        from unittest.mock import Mock
        response = Mock()
        response.json.return_value = {"message":{"items":[
            {"DOI":"10.0000/test", "title":["Bloom"], "abstract":"<p>Field survey</p>"},
            {"title":["No abstract"], "DOI":"10.0000/other"}]}}
        with patch.object(web_sources,"get",side_effect=[httpx.ReadTimeout("test"),response]):
            hits = web_sources.papers("harmful algal blooms")
        self.assertEqual(len(hits),1)
        self.assertEqual(hits[0]["provider"],"Crossref")
        self.assertEqual(hits[0]["snippet"],"Field survey")
        self.assertEqual(hits[0]["url"],"https://doi.org/10.0000/test")
