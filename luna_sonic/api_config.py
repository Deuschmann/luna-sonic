"""Read local API settings as data, without executing a shell or logging secrets."""
from dataclasses import dataclass, field
import os
from pathlib import Path


@dataclass(frozen=True)
class APISettings:
    api_key: str = field(repr=False)
    model: str
    base_url: str

    @classmethod
    def load(cls, path):
        names = {'OPENAI_API_KEY', 'LUNA_MODEL', 'OPENAI_BASE_URL'}
        values = {name: os.environ.get(name, '') for name in names}
        path = Path(path)
        if path.exists():
            for line in path.read_text(encoding='utf-8-sig').splitlines():
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                if line.startswith('export '):
                    line = line[7:]
                name, separator, value = line.partition('=')
                if separator and name.strip() in names:
                    value = value.strip()
                    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                        value = value[1:-1]
                    values[name.strip()] = value
        for name in ('OPENAI_API_KEY', 'LUNA_MODEL'):
            if not values[name]:
                raise ValueError(f'{name} is empty in the API configuration')
        return cls(values['OPENAI_API_KEY'], values['LUNA_MODEL'],
                   values['OPENAI_BASE_URL'] or 'https://api.openai.com/v1')
