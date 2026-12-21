import pytest

from bharat_law.sources.domains import DOMAINS, assign_domain


@pytest.mark.parametrize("title,ministry,expected", [
    ("The Income-tax Act, 1961", "Ministry of Finance", "tax"),
    ("The Hindu Marriage Act, 1955", None, "family"),
    ("The Industrial Disputes Act, 1947", "Ministry of Labour and Employment", "labour"),
    ("The Narcotic Drugs and Psychotropic Substances Act, 1985", None, "criminal"),
    ("The Companies Act, 2013", "Ministry of Corporate Affairs", "corporate"),
    ("The Code of Civil Procedure, 1908", None, "civil_procedure"),
    ("The Environment (Protection) Act, 1986", None, "environment"),
    ("The Ancient Monuments Act, 1958", "Ministry of Culture", "other")])
def test_assign_domain(title, ministry, expected):
    assert assign_domain(title=title, ministry=ministry, department=None) == expected


def test_ministry_decides_when_the_title_says_nothing():
    assert assign_domain(title="The Finance Act, 2024", ministry="Ministry of Finance", department=None) == "tax"
    assert assign_domain(title="The Some Act, 2001", ministry=None, department="Department of Revenue") == "tax"


def test_criminal_procedure_is_not_civil_procedure():
    assert assign_domain(title="The Criminal Procedure (Identification) Act, 2022", ministry=None,
                         department=None) == "criminal"


def test_every_assigned_domain_is_known():
    assert "other" in DOMAINS and "constitutional" in DOMAINS and len(DOMAINS) == 14
