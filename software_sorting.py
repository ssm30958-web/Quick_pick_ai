def assign_bin(quality_grade):
    grade = str(quality_grade).strip().upper()
    if grade == "A":
        return "B1 - Premium"
    elif grade == "B":
        return "B2 - Standard"
    else:
        return "B3 - Low Grade"