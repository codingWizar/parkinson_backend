import pkg from 'pg';
const { Pool } = pkg;

const pool = new Pool({
  user: 'postgres',
  host: 'localhost',
  database: 'speech_app',
  password: 'your_password',
  port: 5432,
});

export default pool;
