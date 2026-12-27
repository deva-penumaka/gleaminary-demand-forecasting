-- All stores. Sum row-level absolute errors before dividing by sales.
SELECT COALESCE(week,'All weeks') AS period, model,
       ROUND(100.0 * SUM(abs_error)/NULLIF(SUM(actual),0),3) AS wape_pct,
       ROUND(100.0 * SUM(error)/NULLIF(SUM(actual),0),3) AS bias_pct
FROM (SELECT * FROM forecast UNION ALL
      SELECT NULL,day,outage,model,rows_scored,actual,forecast,abs_error,error FROM forecast)
GROUP BY week,model ORDER BY week,wape_pct;
