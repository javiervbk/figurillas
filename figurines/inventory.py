"""Inventory numbers. Crops are named <inventory number>[ <suffix>]_obj<NN>."""
import re


def written_number(crop):
    """Inventory number as written in the file name."""
    return re.sub(r"_obj\d+$", "", str(crop)).split(" ")[0]


def piece(crop):
    """Number that identifies the object: without collection prefix or leading zeros."""
    prefix, _, number = written_number(crop).partition("-")
    return re.sub(r"[^0-9]", "", number or prefix).lstrip("0")


def digits(number):
    """Key used to look up the catalog: all the digits, as written."""
    return re.sub(r"[^0-9]", "", str(number)) or None
