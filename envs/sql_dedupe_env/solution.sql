-- Reference policy: one pure-SQL answer that reaches reward 1.0 on any seed.
CREATE TEMP TABLE norm AS
  SELECT id, lower(trim(email, ' ' || char(9) || char(10) || char(13))) AS ne, name, created_at
  FROM users WHERE email IS NOT NULL;
CREATE TEMP TABLE keep AS SELECT ne, MIN(id) AS kid FROM norm GROUP BY ne;
CREATE TEMP TABLE map AS SELECT n.id AS old, k.kid AS new FROM norm n JOIN keep k USING (ne);
UPDATE orders SET user_id = (SELECT new FROM map WHERE old = orders.user_id)
  WHERE user_id IN (SELECT old FROM map WHERE old <> new);
UPDATE addresses SET user_id = (SELECT new FROM map WHERE old = addresses.user_id)
  WHERE user_id IN (SELECT old FROM map WHERE old <> new);
UPDATE users SET
  email = (SELECT ne FROM norm WHERE norm.id = users.id),
  name = COALESCE((SELECT n.name FROM norm n JOIN keep k USING (ne)
                   WHERE k.kid = users.id AND n.name <> '' ORDER BY n.id LIMIT 1), name),
  created_at = (SELECT MIN(n.created_at) FROM norm n JOIN keep k USING (ne) WHERE k.kid = users.id)
  WHERE id IN (SELECT kid FROM keep);
DELETE FROM users WHERE id IN (SELECT old FROM map WHERE old <> new);
DELETE FROM addresses WHERE id NOT IN (SELECT MIN(id) FROM addresses GROUP BY user_id, line);
CREATE UNIQUE INDEX users_email_unique ON users(email);
PRAGMA user_version = 2;
