import pandas as pd

def username_features(username):
    return {
        "username_length": len(username),
        "digit_count": sum(c.isdigit() for c in username),
        "special_char_count": sum(not c.isalnum() for c in username)
    }

def activity_features(row):
    ratio = row['followers'] / (row['following'] + 1)
    return [row['posts'], row['followers'], row['following'], ratio]
