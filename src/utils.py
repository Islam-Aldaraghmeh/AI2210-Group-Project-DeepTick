def rename(old_name, new_part):
    parts = old_name.split("_")
    parts.insert(-1, new_part)
    new_name = "_".join(parts)
    return new_name