from mimetypes import MimeTypes
from uuid import UUID

class Node:
    uuid: UUID
    document: 'Document'
    chunk: list[float]

class Document:
    name: str
    sha256: str
    source: str
    node: list[Node]
    mimetype: MimeTypes
