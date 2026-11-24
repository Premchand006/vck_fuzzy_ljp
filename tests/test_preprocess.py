from src.data import preprocess as P


def test_ildc_artifact_reversal():
    freq = {"court": 500, "could": 50, "contention": 40, "counsel": 30, "company": 20, "notice": 60,
            "nothing": 20, "normal": 10, "reason": 90, "note": 30, "none": 5, "consideration": 40}
    P.set_word_freq(freq)
    s = ("The companyrt does number sit as a companyrt of appeal. More often than number, it companyld. "
         "The companytention of companynsel; companypany issued numberice; numberhing; numberreason; "
         "numbermal; numbere; a number of cases; Civil Appeal No. 5; companyxyzq stays.")
    out, counts = P.fix_ildc_artifacts(s)
    assert "The court does not sit as a court of appeal" in out
    assert "More often than not" in out and "it could" in out
    assert "contention of counsel" in out and "company issued notice" in out
    assert "nothing; no reason; normal; note;" in out
    assert "a number of cases" in out and "No. 5" in out      # real uses untouched
    assert "companyxyzq stays" in out                          # unknown -> unchanged
    P.set_word_freq({})


def test_abbreviation_protection():
    sents, _ = P.split_sentences("The appeal under Art. 136 was heard by Hon'ble Mr. Justice Rao. It was listed again today.",
                                 ["Art.", "Mr.", "Hon'ble"], 1, 100)
    assert len(sents) == 2 and sents[0][0].startswith("The appeal under Art. 136")
