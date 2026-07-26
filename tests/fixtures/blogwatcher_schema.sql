-- BlogWatcher's SQLite schema, captured verbatim from a database created by
-- the pinned binary (deployment/build_blogwatcher.sh, commit 60a413a) via
-- `sqlite3 blogwatcher.db .schema`.
--
-- Tests seed scratch databases from this file so the unit suite exercises
-- the real external schema (spec 8.3) without needing the platform-specific
-- binary, which is gitignored and absent on a fresh clone.

CREATE TABLE blogs (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    url TEXT NOT NULL UNIQUE,
    feed_url TEXT,
    scrape_selector TEXT,
    user_agent TEXT,
    last_scanned TIMESTAMP
);

CREATE TABLE articles (
    id INTEGER PRIMARY KEY,
    blog_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    url TEXT NOT NULL UNIQUE,
    published_date TIMESTAMP,
    discovered_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    is_read BOOLEAN DEFAULT FALSE,
    FOREIGN KEY (blog_id) REFERENCES blogs(id)
);
