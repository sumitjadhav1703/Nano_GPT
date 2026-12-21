"""First names for swaps. Names that double as everyday words or places are left out on purpose."""

FEMALE = frozenset("""
Abby Abigail Ada Adele Adelaide Adriana Agatha Agnes Aisha Alana Alejandra Alexandra Alice Alicia Alina Alison Aliyah
Alma Althea Alyssa Amanda Amara Amelia Amina Amira Amy Ana Anastasia Andrea Angela Angelina Anika Anita Ann
Anna Annabel Anne Annie Antonia Anya Ariana Arlene Asha Astrid Audrey Ava Ayesha Barbara Beatrice
Beatrix Becky Bella Bernadette Bertha Beth Bethany Betsy Betty Bianca Bonnie Brenda Brianna Bridget Brooke Camila
Camille Carla Carmen Carolina Caroline Carrie Cassandra Cassie Catherine Cecilia Celia Celine Chiara Chloe
Christina Cindy Claire Clara Clarissa Claudia Colette Cora Cordelia Corinne Daniela Daphne Deborah Deepa Delia
Delilah Denise Diana Dina Dolores Dora Doris Dorothy Edith Edna Eileen Elaine Eleanor Elena Eliza Elizabeth Ella
Ellen Ellie Elodie Eloise Elsa Elsie Emilia Emily Emma Erica Erin Esme Esmeralda Esperanza Estelle Esther Ethel
Eva Evelyn Fatima Felicia Fiona Frances Francesca Freya Frida Gabriela Gabriella Gemma Genevieve Geraldine
Gertrude Gina Giselle Gita Giulia Gloria Greta Gretchen Gwen Gwendolyn Hailey Hana Hanna Hannah Harriet Helen Helena
Henrietta Hermione Hilda Ida Ilana Imani Imogen Indira Ines Ingrid Irene Irina Irma Isabel Isabella Isla Jackie Jane
Janet Janice Jasmin Jenna Jennifer Jenny Jessica Jill Joan Joanna Jocelyn Johanna Josephine Judith Judy Julia Juliana
Julie Juliet Karen Karina Kate Katherine Kathleen Kathy Katie Katrina Kavya Keiko Kendra Keisha Kiara
Kirsten Kristen Lara Larissa Laura Lauren Lavinia Layla Leah Leila Lena Leona Leticia Lidia Lila Lilian Lillian Lily
Linda Lisa Livia Lola Lorena Lorraine Louisa Louise Lucia Lucille Lucinda Lucy Luisa Lydia Mabel Madeleine Madeline
Maggie Maisie Margaret Margot Maria Mariam Mariana Marianne Marie Marina Marisol Marjorie Marlene Martha
Martina Mary Matilda Maya Meera Megan Melanie Melinda Melissa Mia Michelle Mila Mildred Millie Mina Minerva Miranda
Miriam Molly Monica Monique Muriel Nadia Nadine Nancy Naomi Natalia Natalie Natasha Nell Nellie Nia Nicole Nina Noelle
Nora Norma Octavia Odette Olga Olivia Oona Ophelia Paige Pamela Patricia Paula Paulina Petra Phoebe Phyllis Pippa
Polly Priscilla Priya Rachel Ramona Rebecca Regina Renata Rhoda Rita Roberta Rosa Rosalie Rosalind Rosanna Rosemarie
Rosie Roxanne Ruth Sabrina Sadie Sally Salma Samantha Sara Sarah Selena Selma Serena Shanti Sharon Sheila Shirley
Sienna Simone Sofia Sonia Sophia Sophie Stella Stephanie Sue Susan Susanna Susie Suzy Suzanne Sylvia Tabitha Tamara
Tania Tara Tatiana Teresa Tessa Thea Thelma Theresa Tilly Tina Tracy Trisha Ursula Valentina Valerie Vanessa Vera
Veronica Viola Violeta Vivian Viviana Wanda Wendy Wilhelmina Winifred Winona Yasmin Yolanda Yvette Yvonne Zainab Zara
Zelda Zoe Zora Zuri
""".split())

MALE = frozenset("""
Aaron Abdul Abel Abraham Adam Adrian Ahmed Aidan Akira Alan Albert Alberto Alejandro Alexander Alfred Alfredo Alonso
Alvin Amir Amos Anand Anders Andre Andrew Andres Angus Anthony Antonio Archie Arjun Arlo Armando Arnold Arthur Arturo
Arun Asher Ashton Augustus Barnaby Barry Bartholomew Basim Ben Benjamin Benny Bernard Bert Bob Boris Bradley Brandon
Brendan Brian Bruce Bruno Bryan Byron Caleb Calvin Carl Carlos Cedric Cesar Charles Christopher
Clarence Clark Claude Clayton Clifford Clyde Colin Conrad Cormac Cornelius Craig Curtis Cyril Cyrus Damian
Damon Dan Daniel Danny Darius Darren Dave David Declan Dennis Derek Desmond Dexter Diego Dmitri Dominic Donald
Douglas Duncan Dustin Dwight Dylan Eddie Edgar Edmund Eduardo Edward Edwin Elias Elijah Elliot Ellis Elmer
Emil Emilio Emmanuel Emmett Enrique Eric Ernest Ernie Esteban Ethan Eugene Evan Ezekiel Ezra Fabian Felipe Felix
Ferdinand Fergus Fernando Finley Finn Floyd Francisco Franco Franklin Fred Freddie Freddy Frederick Gabriel Gareth
Gary Gavin Geoffrey George Gerald Gerard Gilbert Giovanni Gordon Graham Greg Gregory Guillermo Gustavo Hakim Hamish
Hamza Hans Harold Harris Harrison Harry Harvey Hassan Hector Henrik Henry Herbert Herman Hiroshi Horace Howard
Hubert Hugo Humphrey Ian Ibrahim Idris Ignacio Igor Imran Irving Isaac Isaiah Ivan Jack Jackson Jacob Jaime Jake Jamal
James Jared Jason Javier Jeff Jeffrey Jeremiah Jeremy Jerome Jerry Jim Jimmy Joaquin Joe Joel Johan John Johnny Jonah
Jonas Jonathan Jorge Jose Joseph Joshua Juan Julian Julio Julius Kareem Karim Karl Keith Kenneth Kenji Kevin Kofi
Kurt Kwame Kyle Lamar Lars Lawrence Leandro Leo Leon Leonard Leonardo Leopold Leroy Levi Liam Linus
Lionel Lloyd Logan Lorenzo Louis Lucas Luca Luis Luka Luke Luther Malcolm Malik Manuel Marco Marcus Mario
Martin Marvin Mateo Matt Matteo Matthew Maurice Max Maxwell Melvin Micah Michael Miguel Mike Mikhail Milo
Milton Murray Nasir Nate Nathan Nathaniel Ned Neil Nelson Nicholas Nicolas Nigel Nikhil Nikolai Noah
Norman Olaf Oliver Omar Oscar Osman Otis Otto Owen Pablo Patrick Paul Pedro Percy Pete Peter Philip Pierre
Rafael Raj Rajesh Ralph Ramon Randall Raphael Rashid Raul Ravi Raymond Reginald Reuben Ricardo Richard Robert Roberto
Roderick Rodney Rodrigo Roger Rohan Roland Roman Romeo Ronald Ronan Ross Rudolph Rufus Rupert Russell Salim Samir
Samson Samuel Sanjay Saul Scott Sean Sebastian Sergio Seth Seymour Shane Sidney Silas Simon Solomon Stanley
Stefan Stephen Steve Steven Stuart Sven Tariq Ted Teddy Terrence Theo Theodore Thomas Tim Timmy Timothy Toby Tom
Tomas Tommy Tobias Tristan Tyler Ulysses Vernon Victor Vijay Vikram Vincent Virgil Vladimir Wallace Walter
Warren Wendell Wesley Wilbur Wilfred William Winston Xavier Yusuf Zachary Zane Zeke
""".split())

# Swapped out only when the pronouns settle the question, and never swapped in.
UNISEX = frozenset("""
Addison Alex Ali Andy Ashley Avery Bailey Bobby Billy Blake Cameron Casey Charlie Chris Dana Elliott Emery Frankie
Hayden Jamie Jean Jesse Jessie Jo Jordan Jules Kai Kelly Kim Lee Leslie Mika Morgan Nicky Noor Parker Quinn Reese Remy
Riley Robbie Rory Rowan Sam Sammy Sasha Shannon Skyler Stevie Taylor Terry Toni Yuki
""".split())
